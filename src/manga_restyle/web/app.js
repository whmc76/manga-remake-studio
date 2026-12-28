const state = {
  styles: [],
  config: null,
  project: null,
  activeIndex: 0,
  selected: new Set(),
  viewMode: "split",
  eventSource: null,
};

const $ = (id) => document.getElementById(id);

const STATUS_LABELS = {
  pending: "待处理",
  analyzing: "分析中",
  analyzed: "已分析",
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

function setMessage(text, detail = "", isError = false) {
  $("job-message").textContent = text;
  $("job-message").style.color = isError ? "var(--err)" : "";
  $("job-detail").textContent = detail;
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
    const llmEl = $("status-llm");
    if (data.llm.ok) {
      llmEl.dataset.state = "ok";
      llmEl.textContent = `VLM ${data.llm.active_model}`;
      populateDatalist("llm-model-list", data.llm.models);
    } else {
      llmEl.dataset.state = "error";
      llmEl.textContent = "VLM 未连接";
    }

    const comfyEl = $("status-comfy");
    if (data.comfy.ok) {
      comfyEl.dataset.state = data.comfy.model_error ? "error" : "ok";
      comfyEl.textContent = data.comfy.model_error
        ? "ComfyUI 缺少模型"
        : `ComfyUI v${data.comfy.version}`;
      populateDatalist("unet-list", data.comfy.unets);
      populateDatalist("clip-list", data.comfy.clips);
      populateDatalist("vae-list", data.comfy.vaes);
      populateDatalist("lora-list", data.comfy.loras);
    } else {
      comfyEl.dataset.state = "error";
      comfyEl.textContent = "ComfyUI 未连接";
    }
  } catch (err) {
    setMessage(`服务检测失败: ${err.message}`, "", true);
  }
}

async function loadStyles() {
  const data = await api("/api/styles");
  state.styles = data.styles || [];
  const select = $("style-select");
  select.replaceChildren();
  for (const s of state.styles) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = `${s.name_zh} / ${s.name_en}`;
    select.appendChild(opt);
  }
  updateStyleDescription();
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
  $("cfg-preset").value = c.workflow_preset || "qwen_image_21_lightning";
  $("cfg-custom-wf").value = c.custom_workflow_path || "";
  $("cfg-unet").value = c.unet_name || "";
  $("cfg-clip").value = c.clip_name || "";
  $("cfg-vae").value = c.vae_name || "";
  $("cfg-lora").value = c.lora_name || "";
  $("cfg-res").value = c.resolution || 1024;
  $("cfg-steps").value = c.steps || 4;
  $("cfg-cfg").value = c.cfg ?? 1.0;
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

function renderProject() {
  const p = state.project;
  const hasProj = Boolean(p && p.pages && p.pages.length);

  $("btn-auto").disabled = !hasProj;
  $("btn-analyze").disabled = !hasProj;
  $("btn-render").disabled = !hasProj;
  $("btn-gen-bible").disabled = !hasProj;
  $("btn-rerender-current").disabled = !hasProj;
  $("btn-save-prompt").disabled = !hasProj;
  $("btn-open-output").disabled = !hasProj;

  if (!hasProj) {
    $("page-count").textContent = "0 页";
    $("btn-export-cbz").disabled = true;
    return;
  }

  $("folder-path").value = p.source_dir || "";
  $("style-select").value = p.style_preset || "cinematic_live_action";
  updateStyleDescription();
  $("custom-style").value = p.custom_style || "";
  $("casting-note").value = p.casting_note || "";
  $("series-bible").value = p.series_bible || "";
  $("use-first-ref").checked = Boolean(p.use_first_output_as_ref);

  const policyInput = document.querySelector(`input[name="bubble-policy"][value="${p.bubble_policy}"]`);
  if (policyInput) policyInput.checked = true;

  const refImg = $("ref-preview");
  if (p.reference_image_url) {
    refImg.src = p.reference_image_url;
    refImg.hidden = false;
    $("btn-clear-ref").hidden = false;
  } else {
    refImg.hidden = true;
    $("btn-clear-ref").hidden = true;
  }

  const doneCount = p.pages.filter((pg) => Boolean(pg.output_url)).length;
  $("btn-export-cbz").disabled = doneCount === 0;
  $("page-count").textContent = `${p.pages.length} 页 · ${doneCount} 完成`;

  renderPageList();
  selectActivePage(Math.min(state.activeIndex, p.pages.length - 1));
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
    img.width = 48;
    img.height = 64;
    img.src = pg.thumb_url;
    img.alt = pg.filename;

    const info = document.createElement("div");
    info.className = "page-info";

    const name = document.createElement("div");
    name.className = "page-name";
    name.textContent = `${pg.index + 1}. ${pg.filename}`;

    const st = document.createElement("div");
    st.className = "page-state";
    st.dataset.status = pg.status;
    st.textContent = STATUS_LABELS[pg.status] || pg.status;

    info.append(name, st);
    li.append(cb, img, info);
    li.addEventListener("click", () => selectActivePage(pg.index));
    list.appendChild(li);
  }
}

function updatePageListItem(pg) {
  const el = document.querySelector(`.page-item[data-index="${pg.index}"]`);
  if (!el) return;
  const st = el.querySelector(".page-state");
  if (st) {
    st.dataset.status = pg.status;
    st.textContent = STATUS_LABELS[pg.status] || pg.status;
  }
}

function selectActivePage(index) {
  const p = state.project;
  if (!p || !p.pages[index]) return;
  state.activeIndex = index;
  const pg = p.pages[index];

  document.querySelectorAll(".page-item").forEach((el) => {
    el.setAttribute("aria-selected", Number(el.dataset.index) === index ? "true" : "false");
  });

  $("stage-title").textContent = pg.filename;
  $("stage-subtitle").textContent = `${index + 1} / ${p.pages.length} · ${pg.width}×${pg.height}`;
  $("page-summary").textContent = pg.error
    ? `错误：${pg.error}`
    : pg.scene_summary || "尚未分析本页内容。";
  $("page-prompt").value = pg.edit_prompt || "";
  $("page-neg").value = pg.negative_prompt || "";
  $("page-seed").value = pg.seed != null ? String(pg.seed) : "";

  renderStage();
}

function renderStage() {
  const p = state.project;
  const pg = p?.pages[state.activeIndex];
  $("empty-stage").hidden = Boolean(pg);
  $("compare-split").hidden = true;
  $("compare-side").hidden = true;
  $("compare-single").hidden = true;
  if (!pg) return;

  const hasOut = Boolean(pg.output_url);
  if (state.viewMode === "split" && hasOut) {
    $("compare-split").hidden = false;
    $("img-split-before").src = pg.source_url;
    $("img-split-after").src = pg.output_url;
  } else if (state.viewMode === "side" && hasOut) {
    $("compare-side").hidden = false;
    $("img-side-before").src = pg.source_url;
    $("img-side-after").src = pg.output_url;
  } else {
    $("compare-single").hidden = false;
    $("img-single").src = state.viewMode === "restyled" && hasOut ? pg.output_url : pg.source_url;
  }
}

async function saveProjectSettings() {
  if (!state.project) return;
  const policy = document.querySelector('input[name="bubble-policy"]:checked')?.value || "preserve_bubbles";
  const data = await api("/api/project/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      style_preset: $("style-select").value,
      custom_style: $("custom-style").value,
      casting_note: $("casting-note").value,
      bubble_policy: policy,
      series_bible: $("series-bible").value,
      use_first_output_as_ref: $("use-first-ref").checked,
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

async function triggerJob(endpoint, { force = false, autoBible = true, indices = null } = {}) {
  try {
    await saveProjectSettings();
    const target = indices || getSelectedIndices();
    $("job-progress").hidden = false;
    $("job-progress").removeAttribute("value");
    $("btn-cancel-job").hidden = false;
    await api(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ page_indices: target, auto_bible: autoBible, force }),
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
  es.onmessage = async (msg) => {
    let evt;
    try {
      evt = JSON.parse(msg.data);
    } catch {
      return;
    }

    if (evt.type === "job_started") {
      $("job-progress").hidden = false;
      $("btn-cancel-job").hidden = false;
      setMessage("任务执行中...");
    } else if (evt.type === "stage" || evt.type === "page_skipped") {
      setMessage(evt.message || "处理中...", evt.total ? `${evt.current || 0}/${evt.total}` : "");
    } else if (evt.type === "bible_ready") {
      $("series-bible").value = evt.series_bible || "";
      if (state.project) state.project.series_bible = evt.series_bible || "";
      setMessage(evt.message || "角色设定集已生成");
    } else if (evt.type === "page_update") {
      const pg = state.project?.pages[evt.index];
      if (pg) {
        pg.status = evt.status || pg.status;
        if (evt.scene_summary !== undefined) pg.scene_summary = evt.scene_summary;
        if (evt.edit_prompt !== undefined) pg.edit_prompt = evt.edit_prompt;
        if (evt.negative_prompt !== undefined) pg.negative_prompt = evt.negative_prompt;
        if (evt.seed !== undefined) pg.seed = evt.seed;
        if (evt.error !== undefined) pg.error = evt.error;
        if (evt.output_ready) {
          pg.output_url = `/api/images/output/${evt.index}?t=${Date.now()}`;
        }
        updatePageListItem(pg);
        if (evt.index === state.activeIndex) selectActivePage(evt.index);
        const doneCount = state.project.pages.filter((x) => Boolean(x.output_url)).length;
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
      const detail = evt.max ? `采样步数 ${evt.value}/${evt.max}` : "";
      $("job-detail").textContent = detail;
    } else if (evt.type === "job_done") {
      $("job-progress").hidden = true;
      $("btn-cancel-job").hidden = true;
      setMessage(evt.message || "完成", "", Boolean(evt.error));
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

  $("split-slider").addEventListener("input", (e) => {
    $("compare-split").style.setProperty("--split-pos", `${e.target.value}%`);
  });

  $("style-select").addEventListener("change", () => {
    updateStyleDescription();
    saveProjectSettings().catch(() => {});
  });

  $("custom-style").addEventListener("change", () => saveProjectSettings().catch(() => {}));
  $("casting-note").addEventListener("change", () => saveProjectSettings().catch(() => {}));
  $("series-bible").addEventListener("change", () => saveProjectSettings().catch(() => {}));
  $("use-first-ref").addEventListener("change", () => saveProjectSettings().catch(() => {}));
  document.querySelectorAll('input[name="bubble-policy"]').forEach((r) => {
    r.addEventListener("change", () => saveProjectSettings().catch(() => {}));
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

  $("btn-auto").addEventListener("click", () => triggerJob("/api/jobs/auto", { autoBible: true }));
  $("btn-analyze").addEventListener("click", () => triggerJob("/api/jobs/analyze", { autoBible: false, force: true }));
  $("btn-render").addEventListener("click", () => triggerJob("/api/jobs/render", { autoBible: false, force: false }));
  $("btn-rerender-current").addEventListener("click", () =>
    triggerJob("/api/jobs/render", { autoBible: false, force: true, indices: [state.activeIndex] })
  );
  $("btn-gen-bible").addEventListener("click", () =>
    triggerJob("/api/jobs/bible", { autoBible: false })
  );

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
      Object.assign(state.project.pages[state.activeIndex], data.page);
      updatePageListItem(state.project.pages[state.activeIndex]);
      setMessage("已保存当前页提示词");
    } catch (err) {
      setMessage(`保存失败：${err.message}`, "", true);
    }
  });

  $("btn-export-cbz").addEventListener("click", () => {
    window.location.href = "/api/project/export-cbz";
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
          steps: parseInt($("cfg-steps").value, 10) || 4,
          cfg: parseFloat($("cfg-cfg").value) || 1.0,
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
  await Promise.all([loadStyles(), loadConfig(), refreshHealth()]);
  const existing = await api("/api/project");
  if (existing.project) {
    state.project = existing.project;
    renderProject();
  }
}

init();
