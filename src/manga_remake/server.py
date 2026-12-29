"""FastAPI server exposing REST endpoints, instant retypeset, SSE stream, and Web GUI."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .artifacts import ProjectWriteLock, ProjectWriteLockError, evaluate_page_verification
from .comfy_client import ComfyUIClient
from .config import AppConfig, load_config, save_config
from .harness import MangaRemakeHarness
from .llm_client import LocalVLMClient
from .memory import NON_STORY_ROLES, is_minor_extra_character
from .pipeline import (
    SUPPORTED_ARCHIVE_EXTS,
    SUPPORTED_IMAGE_EXTS,
    MangaPipeline,
    ProjectManifest,
    export_project_cbz,
    find_character_sample_refs,
    make_thumbnail,
    open_or_create_project,
)
from .styles import LANGUAGE_OPTIONS, TextMode, load_styles
from .translator import BubbleItem
from .typesetter import probe_fonts
from .workflows import auto_select_models

WEB_DIR = Path(__file__).parent / "web"


class OpenProjectRequest(BaseModel):
    path: str


class ProjectSettingsRequest(BaseModel):
    style_preset: str | None = None
    custom_style: str | None = None
    casting_note: str | None = None
    target_language: str | None = None
    text_mode: TextMode | None = None
    manual_notes: str | None = None
    use_scene_anchor_ref: bool | None = None


class UpdatePromptRequest(BaseModel):
    edit_prompt: str
    negative_prompt: str | None = None
    seed: int | None = None


class UpdateBubblesRequest(BaseModel):
    bubbles: list[BubbleItem] = Field(default_factory=list)


class RetypesetRequest(BaseModel):
    target_language: str | None = None


class CharacterOverrideRequest(BaseModel):
    fields: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    locked: bool = True


class UpdatePanelPlanRequest(BaseModel):
    patch: dict[str, Any] = Field(default_factory=dict)


class RepairPanelsRequest(BaseModel):
    page_index: int
    panel_indices: list[int] = Field(default_factory=list)


class PageLockRequest(BaseModel):
    locked: bool


class CandidatesJobRequest(BaseModel):
    page_index: int
    count: int = Field(default=4, ge=1, le=8)


class SelectCandidateRequest(BaseModel):
    lock: bool = False


class ResolveCastRequest(BaseModel):
    char_ids: list[str] = Field(default_factory=list)


class JobRequest(BaseModel):
    page_indices: list[int] = Field(default_factory=list)
    context_indices: list[int] = Field(default_factory=list)
    target_language: str | None = None
    auto_understand: bool = True
    force: bool = False
    verify_qa: bool = False
    max_reroll_candidates: int = Field(default=3, ge=2, le=4)


class AgentJobRequest(BaseModel):
    goal: str = "理解上下文，重制选中页并输出清晰重排结果，最后视觉自检成图。"
    page_indices: list[int] = Field(default_factory=list)
    max_turns: int = Field(default=16, ge=2, le=40)


class AppState:
    def __init__(self, initial_config: AppConfig | None = None) -> None:
        self.config: AppConfig = initial_config if initial_config is not None else load_config()
        self.manifest: ProjectManifest | None = None
        self.job_task: asyncio.Task | None = None
        self.cancel_event: asyncio.Event | None = None
        self.active_comfy_prompt_id: str = ""
        self.active_job_id: str = ""
        self.job_info: dict[str, Any] = {
            "running": False,
            "job_id": "",
            "project_id": "",
            "kind": "",
            "stage": "",
            "message": "就绪",
            "current": 0,
            "total": 0,
            "step": 0,
            "max_step": 0,
            "error": "",
        }
        self.recent_logs: list[str] = []
        self._subscribers: list[asyncio.Queue[dict[str, Any]]] = []

    def _append_log(self, text: str) -> str:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {text}"
        self.recent_logs.append(line)
        if len(self.recent_logs) > 80:
            self.recent_logs = self.recent_logs[-80:]
        return line

    def emit(self, event: dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "job_started":
            self._append_log(f"任务启动：{event.get('kind', '')}")
        elif etype in (
            "stage",
            "page_update",
            "page_skipped",
            "candidate_update",
            "memory_ready",
            "harness_turn",
            "harness_tool_call",
            "harness_tool_result",
            "harness_compacted",
            "harness_done",
        ):
            if "stage" in event:
                self.job_info["stage"] = event["stage"]
            if "message" in event:
                self.job_info["message"] = event["message"]
                if event["message"]:
                    self._append_log(str(event["message"]))
            if "current" in event:
                self.job_info["current"] = event["current"]
            if "total" in event:
                self.job_info["total"] = event["total"]
        elif etype == "comfy_progress":
            if event.get("event") == "step":
                self.job_info["step"] = event.get("value", 0)
                self.job_info["max_step"] = event.get("max", 0)
        elif etype == "job_done":
            self.job_info["running"] = False
            msg = str(event.get("message", "任务完成"))
            err = str(event.get("error", ""))
            self.job_info["message"] = msg
            self.job_info["error"] = err
            self.job_info["step"] = 0
            self.job_info["max_step"] = 0
            self._append_log(err if err else msg)

        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass


def _project_defaults_from_config(cfg: AppConfig) -> dict[str, Any]:
    return {
        "style_preset": cfg.default_style_preset,
        "custom_style": cfg.default_custom_style,
        "casting_note": cfg.default_casting_note,
        "target_language": cfg.default_target_language,
        "text_mode": cfg.default_text_mode,
        "use_scene_anchor_ref": cfg.default_use_scene_anchor_ref,
    }


def _auto_restore_last_project(config: AppConfig) -> ProjectManifest | None:
    """Restore the last opened manga project on startup without ever blocking server launch."""
    defaults = _project_defaults_from_config(config)
    try:
        if config.last_project_path.strip():
            last_p = Path(config.last_project_path.strip()).expanduser()
            if last_p.exists():
                return open_or_create_project(last_p, config.output_root, defaults=defaults)
        out_root = Path(config.output_root).expanduser().resolve()
        if out_root.exists():
            manifests = sorted(
                out_root.glob("*/project_manifest.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for mf in manifests:
                try:
                    loaded = ProjectManifest.load(mf)
                    if loaded.source_dir and Path(loaded.source_dir).exists():
                        return open_or_create_project(
                            loaded.source_dir, config.output_root, defaults=defaults
                        )
                except Exception:
                    continue
    except Exception:
        return None
    return None


def create_app(initial_config: AppConfig | None = None) -> FastAPI:
    app = FastAPI(title="Manga Remake Studio", version="0.2.0")
    state = AppState(initial_config=initial_config)
    state.manifest = _auto_restore_last_project(state.config)
    app.state.studio = state

    def _serialize_page(p: Any, m: ProjectManifest) -> dict[str, Any]:
        pd = p.model_dump()
        idx = p.index
        ts = int(m.updated_at * 1000)
        lang = m.target_language
        pd["thumb_url"] = f"/api/images/source/{idx}?thumb=1"
        pd["source_url"] = f"/api/images/source/{idx}"
        clean_ok = bool(p.clean_output_path) and Path(p.clean_output_path).exists()
        pd["clean_output_url"] = (
            f"/api/images/output/{idx}?layer=clean&t={ts}" if clean_ok else ""
        )
        active_file = p.active_output_for(lang, m.text_mode)
        if m.text_mode == TextMode.CLEAN_TEXTLESS and clean_ok:
            pd["output_url"] = pd["clean_output_url"]
        elif active_file:
            pd["output_url"] = f"/api/images/output/{idx}?lang={lang}&layer=final&t={ts}"
        else:
            pd["output_url"] = ""
        pd["available_langs"] = [
            k for k, v in p.final_outputs.items() if v and Path(v).exists()
        ]
        live_ver_status, live_ver_reasons = evaluate_page_verification(p, m, lang=lang)
        pd["verification_status"] = live_ver_status
        pd["verification_reasons"] = live_ver_reasons
        lay_obj = getattr(p, "approved_layout", None) or getattr(p, "layout", None)
        pd["approved_panel_count"] = len(lay_obj.render_groups) if (lay_obj and getattr(lay_obj, "render_groups", None)) else 0
        pd["rendered_panel_count"] = len(getattr(p, "panel_artifacts", None) or {})
        tc_obj = getattr(p, "last_text_compose", None)
        pd["text_complete"] = bool(tc_obj.complete) if tc_obj is not None else None
        pd["text_preserved_count"] = len(tc_obj.preserved_ids) if tc_obj is not None else 0
        pd["verified_output_sha256"] = getattr(p, "verified_output_sha256", "")
        pd["gate_blocked"] = bool(getattr(p, "gate_blocked", False))
        pd["gate_issues"] = list(getattr(p, "gate_issues", None) or [])
        pa = getattr(p, "page_audit", None)
        pd["page_audit"] = pa.model_dump() if pa is not None else None
        pd["candidates"] = [
            {
                "index": c.index,
                "seed": c.seed,
                "elapsed_s": c.elapsed_s,
                "label": getattr(c, "label", ""),
                "created_at": getattr(c, "created_at", 0.0),
                "has_clean": bool(c.clean_path and Path(c.clean_path).exists()),
                "has_final": bool(c.final_path and Path(c.final_path).exists()),
                "url": f"/api/images/candidate/{idx}/{c.index}?layer=final&t={ts}",
                "clean_url": f"/api/images/candidate/{idx}/{c.index}?layer=clean&t={ts}",
            }
            for c in (getattr(p, "candidates", None) or [])
        ]
        return pd

    def _serialize_manifest(m: ProjectManifest | None) -> dict[str, Any] | None:
        if m is None:
            return None
        data = m.model_dump()
        ts = int(m.updated_at * 1000)
        data["reference_image_url"] = (
            f"/api/images/reference?t={ts}"
            if m.reference_image_path and Path(m.reference_image_path).exists()
            else ""
        )
        data["pages"] = [_serialize_page(p, m) for p in m.pages]
        return data

    def _require_manifest() -> ProjectManifest:
        if state.manifest is None:
            raise HTTPException(status_code=400, detail="请先打开一个漫画文件夹或压缩包。")
        return state.manifest

    def _ensure_not_running() -> None:
        if (state.job_task and not state.job_task.done()) or bool(state.job_info.get("running")):
            raise HTTPException(status_code=409, detail="已有任务正在运行，请等待完成或先取消。")

    async def _run_job(kind: str, coro_factory) -> dict[str, Any]:
        m_req = _require_manifest()
        _ensure_not_running()
        job_id = uuid.uuid4().hex[:12]
        lock = ProjectWriteLock(Path(m_req.output_dir), owner=f"studio:{kind}:{job_id}")
        try:
            lock.acquire()
        except ProjectWriteLockError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        state.cancel_event = asyncio.Event()
        state.active_job_id = job_id
        state.active_comfy_prompt_id = ""
        state.job_info = {
            "running": True,
            "job_id": job_id,
            "project_id": m_req.project_id,
            "kind": kind,
            "stage": kind,
            "message": "任务启动中...",
            "current": 0,
            "total": 0,
            "step": 0,
            "max_step": 0,
            "error": "",
        }
        state.emit({"type": "job_started", "job_id": job_id, "project_id": m_req.project_id, "kind": kind})

        async def _runner() -> None:
            try:
                res = await coro_factory(state.cancel_event)
                m_cur = state.manifest
                final_status = "done"
                final_msg = "任务已完成"
                final_err = ""
                if res is not None and hasattr(res, "status"):
                    r_stat = str(getattr(res, "status"))
                    if r_stat in ("needs_review", "partial", "cancelled", "error"):
                        final_status = r_stat
                        final_msg = str(getattr(res, "final_summary", "") or f"任务状态：{r_stat}")
                elif m_cur is not None and kind in ("render", "analyze", "auto", "translate", "qa", "resolve_cast"):
                    err_pages = [p.filename for p in m_cur.pages if p.status in ("error", "blocked")]
                    done_pages = [p.filename for p in m_cur.pages if p.status == "done"]
                    if kind == "resolve_cast" and isinstance(res, dict):
                        r_cnt = len(res.get("resolved") or [])
                        rem_cnt = len(res.get("remaining_conflicts") or [])
                        sk_cnt = len(res.get("skipped_locked") or [])
                        final_status = "partial" if rem_cnt else "done"
                        final_msg = (
                            f"Agent 角色冲突核验完成：已消解 {r_cnt} · 仍待确认 {rem_cnt}"
                            + (f" · 跳过锁定 {sk_cnt}" if sk_cnt else "")
                        )
                    elif kind == "qa" and isinstance(res, dict):
                        v_n = len(res.get("verified") or [])
                        h_n = len(res.get("healed") or [])
                        f_n = len(res.get("failed") or [])
                        r_n = len(res.get("needs_review") or [])
                        s_n = len(res.get("skipped_locked") or [])
                        final_status = "partial" if (f_n or r_n) else "done"
                        final_msg = (
                            f"审片完成：通过 {v_n}（含自愈 {h_n}） · 待复核 {r_n} · 未过 {f_n}"
                            + (f" · 跳过锁定 {s_n}" if s_n else "")
                        )
                    elif err_pages and done_pages:
                        final_status = "partial"
                        final_msg = f"部分完成：{len(err_pages)} 页出错/门禁拦截（{', '.join(err_pages[:3])}）"
                    elif err_pages and not done_pages:
                        final_status = "error"
                        final_msg = f"任务存在错误/拦截：{', '.join(err_pages[:3])}"
                        final_err = final_msg
                state.emit({
                    "type": "job_done",
                    "job_id": job_id,
                    "kind": kind,
                    "status": final_status,
                    "message": final_msg,
                    "error": final_err,
                })
            except asyncio.CancelledError:
                state.emit({"type": "job_done", "job_id": job_id, "kind": kind, "status": "cancelled", "message": "任务已取消", "error": ""})
            except Exception as exc:
                state.emit({"type": "job_done", "job_id": job_id, "kind": kind, "status": "error", "message": f"任务失败: {exc}", "error": str(exc)})
            finally:
                state.active_comfy_prompt_id = ""
                lock.release()

        state.job_task = asyncio.create_task(_runner())
        return {"ok": True, "kind": kind, "job_id": job_id, "project_id": m_req.project_id}

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        vlm = LocalVLMClient(
            base_url=state.config.llm_base_url,
            api_key=state.config.llm_api_key,
            model=state.config.llm_model,
        )
        comfy = ComfyUIClient(base_url=state.config.comfy_url)
        async def _probe_gpu_queue() -> dict[str, Any] | None:
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(1.0)) as client:
                    r = await client.get("http://127.0.0.1:30500/gpu/status")
                    if r.status_code == 200:
                        data = r.json()
                        if isinstance(data, dict):
                            return {
                                "active": [str(x.get("owner") or "") for x in (data.get("active") or [])],
                                "queue": [str(x.get("owner") or "") for x in (data.get("queue") or [])],
                            }
            except Exception:
                return None
            return None

        vlm_info, comfy_info, gpu_queue = await asyncio.gather(
            vlm.probe(),
            comfy.probe(),
            _probe_gpu_queue(),
        )
        resolved_models = None
        model_error = ""
        if comfy_info["ok"] and state.config.workflow_preset != "custom":
            try:
                resolved_models = auto_select_models(comfy_info["object_info"], state.config).model_dump()
            except Exception as exc:
                model_error = str(exc)

        safe_comfy = {k: v for k, v in comfy_info.items() if k != "object_info"}
        safe_comfy["resolved_models"] = resolved_models
        safe_comfy["model_error"] = model_error
        return {
            "llm": vlm_info,
            "comfy": safe_comfy,
            "fonts": probe_fonts(state.config.font_path),
            "gpu_queue": gpu_queue,
        }

    @app.get("/api/config")
    async def api_get_config() -> dict[str, Any]:
        return state.config.public_dict()

    @app.put("/api/config")
    async def api_put_config(payload: dict[str, Any]) -> dict[str, Any]:
        _ensure_not_running()
        merged = state.config.model_dump()
        for key, value in payload.items():
            if key in ("llm_api_key", "cloud_llm_api_key", "cloud_image_api_key") and value == "***":
                continue
            if key in merged:
                merged[key] = value
        state.config = AppConfig.model_validate(merged)
        save_config(state.config)
        return state.config.public_dict()

    @app.get("/api/styles")
    async def api_styles() -> dict[str, Any]:
        return {"styles": [s.model_dump() for s in load_styles()]}

    @app.get("/api/languages")
    async def api_languages() -> dict[str, Any]:
        return {
            "languages": LANGUAGE_OPTIONS,
            "text_modes": [m.value for m in TextMode],
        }

    @app.post("/api/projects/open")
    async def api_open_project(req: OpenProjectRequest) -> dict[str, Any]:
        _ensure_not_running()
        try:
            manifest = open_or_create_project(
                req.path,
                state.config.output_root,
                defaults=_project_defaults_from_config(state.config),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state.manifest = manifest
        state.config.last_project_path = manifest.source_dir
        save_config(state.config)
        state.emit({"type": "project_opened", "name": manifest.name})
        return {"project": _serialize_manifest(manifest)}

    @app.post("/api/projects/upload")
    async def api_upload_project(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        _ensure_not_running()
        if not files:
            raise HTTPException(status_code=400, detail="未收到任何文件。")
        upload_dir = Path(state.config.output_root).expanduser().resolve() / f"upload_{int(time.time())}"
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_archive: Path | None = None
        count = 0
        for uf in files:
            name = Path(uf.filename or "file.png").name
            ext = Path(name).suffix.lower()
            data = await uf.read()
            if len(files) == 1 and ext in SUPPORTED_ARCHIVE_EXTS:
                saved_archive = upload_dir / name
                saved_archive.write_bytes(data)
                break
            if ext in SUPPORTED_IMAGE_EXTS:
                (upload_dir / name).write_bytes(data)
                count += 1
        target = saved_archive if saved_archive else upload_dir
        if not saved_archive and count == 0:
            raise HTTPException(status_code=400, detail="上传文件中没有支持的图片或 .cbz/.zip 压缩包。")
        # Re-check after awaiting file reads so upload can never swap projects mid-job!
        _ensure_not_running()
        manifest = open_or_create_project(
            target,
            state.config.output_root,
            defaults=_project_defaults_from_config(state.config),
        )
        state.manifest = manifest
        state.config.last_project_path = manifest.source_dir
        save_config(state.config)
        state.emit({"type": "project_opened", "name": manifest.name})
        return {"project": _serialize_manifest(manifest)}

    @app.get("/api/project")
    async def api_get_project() -> dict[str, Any]:
        return {"project": _serialize_manifest(state.manifest), "job": state.job_info}

    @app.put("/api/project/settings")
    async def api_update_project_settings(req: ProjectSettingsRequest) -> dict[str, Any]:
        m = _require_manifest()
        _ensure_not_running()
        cfg_changed = False
        if req.style_preset is not None:
            m.style_preset = req.style_preset
            state.config.default_style_preset = req.style_preset
            cfg_changed = True
        if req.custom_style is not None:
            m.custom_style = req.custom_style
            state.config.default_custom_style = req.custom_style
            cfg_changed = True
        if req.casting_note is not None:
            m.casting_note = req.casting_note
            state.config.default_casting_note = req.casting_note
            cfg_changed = True
        if req.target_language is not None:
            lang_val = req.target_language.strip() or "zh-CN"
            m.target_language = lang_val
            state.config.default_target_language = lang_val
            cfg_changed = True
        if req.text_mode is not None:
            m.text_mode = req.text_mode
            state.config.default_text_mode = req.text_mode.value
            cfg_changed = True
        if req.manual_notes is not None:
            m.book_memory.manual_notes = req.manual_notes
        if req.use_scene_anchor_ref is not None:
            m.use_scene_anchor_ref = req.use_scene_anchor_ref
            state.config.default_use_scene_anchor_ref = req.use_scene_anchor_ref
            cfg_changed = True
        m.save()
        if cfg_changed:
            save_config(state.config)
        return {"project": _serialize_manifest(m)}

    @app.post("/api/project/reference-image")
    async def api_upload_ref(file: UploadFile = File(...)) -> dict[str, Any]:
        m = _require_manifest()
        _ensure_not_running()
        ext = Path(file.filename or "ref.png").suffix.lower() or ".png"
        if ext not in SUPPORTED_IMAGE_EXTS:
            raise HTTPException(status_code=400, detail="仅支持图片格式参考图。")
        raw_bytes = await file.read()
        _ensure_not_running()
        ref_path = Path(m.output_dir) / f"style_reference{ext}"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_bytes(raw_bytes)
        m.reference_image_path = str(ref_path)
        m.save()
        return {"project": _serialize_manifest(m)}

    @app.delete("/api/project/reference-image")
    async def api_clear_ref() -> dict[str, Any]:
        m = _require_manifest()
        _ensure_not_running()
        m.reference_image_path = ""
        m.save()
        return {"project": _serialize_manifest(m)}

    @app.put("/api/project/pages/{index}/prompt")
    async def api_update_page_prompt(index: int, req: UpdatePromptRequest) -> dict[str, Any]:
        m = _require_manifest()
        _ensure_not_running()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        from .artifacts import compute_plan_hash

        page = m.pages[index]
        page.edit_prompt = req.edit_prompt.strip()
        if req.negative_prompt is not None:
            page.negative_prompt = req.negative_prompt.strip()
        if req.seed is not None:
            page.seed = req.seed
        page.plan_revision = compute_plan_hash(page)
        page.verification_status = "unverified"
        page.verified_output_sha256 = ""
        page.verified_plan_revision = ""
        page.verification_stamp = None
        if page.edit_prompt and page.status == "pending":
            page.status = "analyzed"
        m.save()
        return {"page": _serialize_page(page, m)}

    @app.put("/api/project/pages/{index}/bubbles")
    async def api_update_page_bubbles(index: int, req: UpdateBubblesRequest) -> dict[str, Any]:
        m = _require_manifest()
        _ensure_not_running()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        from .artifacts import compute_plan_hash

        page = m.pages[index]
        page.bubbles = list(req.bubbles)
        page.bubbles_user_edited = True
        page.plan_revision = compute_plan_hash(page)
        page.verification_status = "unverified"
        page.verified_output_sha256 = ""
        page.verified_plan_revision = ""
        page.verification_stamp = None
        m.save()
        return {"page": _serialize_page(page, m)}

    @app.post("/api/project/pages/{index}/retypeset")
    async def api_retypeset_page(
        index: int,
        req: RetypesetRequest | None = None,
    ) -> dict[str, Any]:
        m = _require_manifest()
        _ensure_not_running()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        lang = (req.target_language if req and req.target_language else m.target_language)
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        try:
            out_file = pipe.retypeset_page(index, target_language=lang)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "page": _serialize_page(m.pages[index], m),
            "output_path": str(out_file),
            "elapsed_typeset_s": m.pages[index].elapsed_typeset_s,
            "target_language": lang,
        }

    @app.patch("/api/project/characters/{char_id}")
    async def api_override_character(
        char_id: str,
        req: CharacterOverrideRequest,
    ) -> dict[str, Any]:
        m = _require_manifest()
        _ensure_not_running()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        try:
            prof = pipe.update_character_override(
                char_id,
                req.fields,
                reason=req.reason,
                locked=req.locked,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"character": prof.model_dump(), "project": _serialize_manifest(m)}

    @app.patch("/api/project/pages/{index}/panels/{panel_index}")
    async def api_patch_panel(
        index: int,
        panel_index: int,
        req: UpdatePanelPlanRequest,
    ) -> dict[str, Any]:
        m = _require_manifest()
        _ensure_not_running()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        try:
            panel = pipe.update_panel_plan(index, panel_index, req.patch)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"panel": panel.model_dump(), "page": _serialize_page(m.pages[index], m)}

    @app.get("/api/project/pages/{index}/panels/{panel_index}/image")
    async def api_panel_image(
        index: int,
        panel_index: int,
        layer: str = Query("rendered"),
    ):
        m = _require_manifest()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        page = m.pages[index]
        if layer == "source":
            from .panels import crop_panel

            pipe_lay = MangaPipeline(state.config, m, emit=state.emit)
            layout = pipe_lay.get_page_layout(index).as_detected_panels()
            dp = next((d for d in layout if d.panel_index == panel_index), None)
            if dp is None:
                raise HTTPException(status_code=404, detail="Panel not found.")
            crop_dir = Path(m.output_dir) / "panels" / "_inspect"
            crop_dir.mkdir(parents=True, exist_ok=True)
            out_crop = crop_dir / f"src_{index:04d}_p{panel_index:02d}.png"
            out_crop.write_bytes(crop_panel(Path(page.source_path), dp))
            return FileResponse(out_crop, media_type="image/png")
        art = page.panel_artifacts.get(panel_index)
        if art is None or not art.image_path or not Path(art.image_path).exists():
            raise HTTPException(status_code=404, detail="Rendered panel artifact not found.")
        return FileResponse(Path(art.image_path), media_type="image/png")

    @app.get("/api/project/pages/{index}/audit")
    async def api_page_audit(index: int) -> dict[str, Any]:
        m = _require_manifest()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        gate = pipe.validate_page_plan(index)
        page = m.pages[index]
        return {
            "page_index": index,
            "gate": gate.model_dump(),
            "audits": {str(k): v.model_dump() for k, v in page.panel_audits.items()},
            "artifacts": {str(k): v.model_dump() for k, v in page.panel_artifacts.items()},
        }

    @app.post("/api/jobs/repair")
    async def api_job_repair(req: RepairPanelsRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        return await _run_job(
            "repair",
            lambda cancel: pipe.repair_panels(
                page_index=req.page_index,
                panel_indices=req.panel_indices,
                cancel_event=cancel,
            ),
        )

    @app.post("/api/project/pages/{index}/lock")
    async def api_page_lock(index: int, req: PageLockRequest) -> dict[str, Any]:
        m = _require_manifest()
        _ensure_not_running()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        page = pipe.set_page_locked(index, req.locked)
        return {"page": _serialize_page(page, m)}

    @app.post("/api/jobs/candidates")
    async def api_job_candidates(req: CandidatesJobRequest) -> dict[str, Any]:
        m = _require_manifest()
        if not (0 <= req.page_index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        if m.pages[req.page_index].locked:
            raise HTTPException(status_code=409, detail="当前页面已锁定，请先解锁再抽卡。")
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        return await _run_job(
            "candidates",
            lambda cancel: pipe.render_page_candidates(
                page_index=req.page_index,
                count=req.count,
                cancel_event=cancel,
            ),
        )

    @app.post("/api/project/pages/{index}/candidates/{cand_idx}/select")
    async def api_select_candidate(
        index: int,
        cand_idx: int,
        req: SelectCandidateRequest | None = None,
    ) -> dict[str, Any]:
        m = _require_manifest()
        _ensure_not_running()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        lock_after = bool(req.lock) if req is not None else False
        try:
            page = pipe.select_page_candidate(index, cand_idx, lock_after=lock_after)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"page": _serialize_page(page, m)}

    @app.get("/api/images/candidate/{index}/{cand_idx}")
    async def api_candidate_image(
        index: int,
        cand_idx: int,
        layer: str = Query(default="final"),
    ) -> FileResponse:
        m = _require_manifest()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        page = m.pages[index]
        cand = next((c for c in page.candidates if c.index == cand_idx), None)
        if cand is None:
            raise HTTPException(status_code=404, detail="Candidate not found.")
        chosen = cand.clean_path if layer == "clean" else (cand.final_path or cand.clean_path)
        if not chosen or not Path(chosen).exists():
            raise HTTPException(status_code=404, detail="Candidate image missing on disk.")
        return FileResponse(Path(chosen), media_type="image/png")

    @app.post("/api/jobs/plan-book")
    async def api_job_plan_book(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        return await _run_job(
            "plan_book",
            lambda cancel: pipe.plan_whole_book(
                page_indices=req.page_indices or None,
                cancel_event=cancel,
                force=req.force,
            ),
        )

    @app.post("/api/jobs/understand")
    async def api_job_understand(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        return await _run_job(
            "understand",
            lambda cancel: pipe.understand_book(
                page_indices=req.page_indices or None,
                cancel_event=cancel,
                force=req.force,
            ),
        )

    @app.post("/api/jobs/translate")
    async def api_job_translate(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        return await _run_job(
            "translate",
            lambda cancel: pipe.translate_pages(
                req.page_indices or [0],
                target_language=req.target_language or m.target_language,
                cancel_event=cancel,
                force=req.force,
                auto_retypeset=True,
            ),
        )

    @app.post("/api/jobs/analyze")
    async def api_job_analyze(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        return await _run_job(
            "analyze",
            lambda cancel: pipe.analyze_pages(
                req.page_indices or [0],
                cancel_event=cancel,
                auto_understand=req.auto_understand,
                context_indices=req.context_indices or None,
                force=req.force,
            ),
        )

    @app.post("/api/jobs/render")
    async def api_job_render(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        return await _run_job(
            "render",
            lambda cancel: pipe.render_pages(
                req.page_indices or [0],
                cancel_event=cancel,
                force=req.force,
            ),
        )

    @app.get("/api/project/quality-report")
    async def api_quality_report() -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        return pipe.build_quality_report()

    @app.get("/api/project/cast")
    async def api_project_cast() -> dict[str, Any]:
        m = _require_manifest()
        bm = m.book_memory
        locked_ids = {
            ov.char_id for ov in (bm.character_overrides or []) if ov.locked
        }
        ch_by_id = {ch.chapter_id: ch for ch in (bm.chapters or [])}
        characters_out: list[dict[str, Any]] = []
        conflict_count = 0

        for prof in (bm.characters or []):
            if prof.gender_status == "conflict":
                conflict_count += 1
            sample_refs = find_character_sample_refs(m, prof, max_items=4)
            is_minor = (
                is_minor_extra_character(prof)
                or (not prof.evidence_quotes and len(sample_refs) < 2 and prof.gender_status != "conflict")
            )
            item = prof.model_dump()
            item["is_locked_override"] = prof.char_id in locked_ids
            item["is_minor_extra"] = is_minor
            item["sample_refs"] = sample_refs
            item["sample_page_indices"] = [int(r["page_index"]) for r in sample_refs]
            item["chapter_titles"] = [
                ch_by_id[cid].title for cid in (prof.chapter_ids or []) if cid in ch_by_id
            ]
            characters_out.append(item)

        return {
            "chapters": [c.model_dump() for c in (bm.chapters or [])],
            "characters": characters_out,
            "conflict_count": conflict_count,
        }

    @app.post("/api/jobs/resolve-cast")
    async def api_job_resolve_cast(req: ResolveCastRequest | None = None) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        char_ids = (req.char_ids or None) if req is not None else None
        return await _run_job(
            "resolve_cast",
            lambda cancel: pipe.resolve_cast_conflicts(char_ids=char_ids, cancel_event=cancel),
        )

    @app.post("/api/jobs/qa")
    async def api_job_qa(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        indices = req.page_indices or [
            p.index for p in m.pages if p.active_output_for(m.target_language, m.text_mode)
        ]
        return await _run_job(
            "qa",
            lambda cancel: pipe.verify_and_heal_pages(
                indices,
                max_reroll_candidates=req.max_reroll_candidates,
                cancel_event=cancel,
            ),
        )

    @app.post("/api/jobs/auto")
    async def api_job_auto(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        return await _run_job(
            "auto",
            lambda cancel: pipe.auto_convert(
                req.page_indices or [0],
                cancel_event=cancel,
                auto_understand=req.auto_understand,
                context_indices=req.context_indices or None,
                force=req.force,
                verify_qa=req.verify_qa,
                max_reroll_candidates=req.max_reroll_candidates,
            ),
        )

    @app.post("/api/jobs/agent")
    async def api_job_agent(req: AgentJobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(
            state.config,
            m,
            emit=state.emit,
            on_prompt_submitted=lambda pid: setattr(state, "active_comfy_prompt_id", pid),
        )
        harness = MangaRemakeHarness(pipe, max_turns=req.max_turns)
        return await _run_job(
            "agent",
            lambda cancel: harness.run(
                goal=req.goal,
                target_pages=req.page_indices or None,
                cancel_event=cancel,
            ),
        )

    @app.get("/api/harness/runs")
    async def api_harness_runs() -> dict[str, Any]:
        m = _require_manifest()
        runs_dir = Path(m.output_dir) / "harness_runs"
        if not runs_dir.exists():
            return {"runs": []}
        runs: list[dict[str, Any]] = []
        for path in sorted(runs_dir.glob("*.jsonl"), reverse=True)[:20]:
            last_finish: dict[str, Any] = {}
            start_evt: dict[str, Any] = {}
            events_count = 0
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    events_count += 1
                    obj = json.loads(line)
                    if obj.get("event") == "start":
                        start_evt = obj
                    elif obj.get("event") == "finish":
                        last_finish = obj
            except Exception:
                continue
            runs.append(
                {
                    "run_id": path.stem,
                    "path": str(path),
                    "events_count": events_count,
                    "goal": last_finish.get("goal") or start_evt.get("goal", ""),
                    "status": last_finish.get("status", "incomplete"),
                    "turns": last_finish.get("turns", 0),
                    "tool_calls_count": last_finish.get("tool_calls_count", 0),
                    "elapsed_s": last_finish.get("elapsed_s", 0.0),
                    "final_summary": last_finish.get("final_summary", ""),
                }
            )
        return {"runs": runs}

    @app.post("/api/jobs/cancel")
    async def api_job_cancel() -> dict[str, Any]:
        if state.cancel_event:
            state.cancel_event.set()
        # Only interrupt ComfyUI when THIS server actually owns an active prompt_id!
        active_pid = state.active_comfy_prompt_id
        if active_pid:
            comfy = ComfyUIClient(base_url=state.config.comfy_url)
            probe = await comfy.probe()
            if probe["ok"]:
                await comfy.interrupt(probe["url"], prompt_id=active_pid)
        return {"ok": True, "interrupted_prompt_id": active_pid}

    @app.get("/api/jobs/status")
    async def api_job_status() -> dict[str, Any]:
        return {**state.job_info, "recent_logs": list(state.recent_logs)}

    @app.get("/api/events")
    async def api_events() -> StreamingResponse:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        state._subscribers.append(queue)

        async def _gen():
            try:
                hello = {
                    "type": "hello",
                    "job": state.job_info,
                    "recent_logs": list(state.recent_logs),
                }
                yield f"data: {json.dumps(hello, ensure_ascii=False)}\n\n"
                while True:
                    try:
                        evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                if queue in state._subscribers:
                    state._subscribers.remove(queue)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.get("/api/images/source/{index}")
    async def api_source_image(index: int, thumb: int = Query(default=0)) -> FileResponse:
        m = _require_manifest()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        src = Path(m.pages[index].source_path)
        if not src.exists():
            raise HTTPException(status_code=404, detail="Source image missing on disk.")
        if thumb:
            thumb_path = make_thumbnail(src, Path(m.output_dir) / "thumbs")
            return FileResponse(thumb_path, media_type="image/jpeg")
        return FileResponse(src)

    @app.get("/api/images/output/{index}")
    async def api_output_image(
        index: int,
        lang: str = Query(default=""),
        layer: str = Query(default="final"),
    ) -> FileResponse:
        m = _require_manifest()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        page = m.pages[index]
        if layer == "clean":
            chosen = page.clean_output_path
        else:
            use_lang = lang or m.target_language
            chosen = page.final_outputs.get(use_lang, "") or page.active_output_for(
                use_lang, m.text_mode
            )
        if not chosen or not Path(chosen).exists():
            raise HTTPException(status_code=404, detail="Output image not generated yet.")
        return FileResponse(Path(chosen), media_type="image/png")

    @app.get("/api/images/reference")
    async def api_reference_image() -> FileResponse:
        m = _require_manifest()
        if not m.reference_image_path or not Path(m.reference_image_path).exists():
            raise HTTPException(status_code=404, detail="No reference image set.")
        return FileResponse(Path(m.reference_image_path))

    @app.get("/api/project/export-cbz")
    async def api_export_cbz(lang: str = Query(default="")) -> FileResponse:
        m = _require_manifest()
        try:
            cbz = export_project_cbz(m, lang=lang or None)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return FileResponse(cbz, media_type="application/vnd.comicbook+zip", filename=cbz.name)

    @app.post("/api/system/open-output")
    async def api_open_output() -> dict[str, Any]:
        m = _require_manifest()
        target = Path(m.output_dir)
        target.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return {"ok": True, "path": str(target)}

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

    return app
