"""FastAPI server exposing REST endpoints, SSE progress stream, and static Web GUI."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .comfy_client import ComfyUIClient
from .config import AppConfig, load_config, save_config
from .llm_client import LocalVLMClient
from .pipeline import (
    SUPPORTED_ARCHIVE_EXTS,
    SUPPORTED_IMAGE_EXTS,
    MangaPipeline,
    ProjectManifest,
    export_project_cbz,
    make_thumbnail,
    open_or_create_project,
)
from .styles import BubblePolicy, load_styles
from .workflows import auto_select_models

WEB_DIR = Path(__file__).parent / "web"


class OpenProjectRequest(BaseModel):
    path: str


class ProjectSettingsRequest(BaseModel):
    style_preset: str | None = None
    custom_style: str | None = None
    casting_note: str | None = None
    bubble_policy: BubblePolicy | None = None
    series_bible: str | None = None
    use_first_output_as_ref: bool | None = None


class UpdatePromptRequest(BaseModel):
    edit_prompt: str
    negative_prompt: str | None = None
    seed: int | None = None


class JobRequest(BaseModel):
    page_indices: list[int] = Field(default_factory=list)
    auto_bible: bool = True
    force: bool = False


class AppState:
    def __init__(self) -> None:
        self.config: AppConfig = load_config()
        self.manifest: ProjectManifest | None = None
        self.job_task: asyncio.Task | None = None
        self.cancel_event: asyncio.Event | None = None
        self.job_info: dict[str, Any] = {
            "running": False,
            "kind": "",
            "stage": "",
            "message": "就绪",
            "current": 0,
            "total": 0,
            "step": 0,
            "max_step": 0,
            "error": "",
        }
        self._subscribers: list[asyncio.Queue[dict[str, Any]]] = []

    def emit(self, event: dict[str, Any]) -> None:
        if event.get("type") in ("stage", "page_update", "page_skipped"):
            if "stage" in event:
                self.job_info["stage"] = event["stage"]
            if "message" in event:
                self.job_info["message"] = event["message"]
            if "current" in event:
                self.job_info["current"] = event["current"]
            if "total" in event:
                self.job_info["total"] = event["total"]
        elif event.get("type") == "comfy_progress":
            if event.get("event") == "step":
                self.job_info["step"] = event.get("value", 0)
                self.job_info["max_step"] = event.get("max", 0)
        elif event.get("type") == "job_done":
            self.job_info["running"] = False
            self.job_info["message"] = event.get("message", "任务完成")
            self.job_info["error"] = event.get("error", "")
            self.job_info["step"] = 0
            self.job_info["max_step"] = 0

        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass


def create_app(initial_config: AppConfig | None = None) -> FastAPI:
    app = FastAPI(title="MangaRestyle Studio", version="0.1.0")
    state = AppState()
    if initial_config is not None:
        state.config = initial_config
    app.state.studio = state

    def _serialize_manifest(m: ProjectManifest | None) -> dict[str, Any] | None:
        if m is None:
            return None
        data = m.model_dump()
        data["reference_image_url"] = (
            f"/api/images/reference?t={int(m.updated_at)}" if m.reference_image_path and Path(m.reference_image_path).exists() else ""
        )
        for p in data["pages"]:
            idx = p["index"]
            p["thumb_url"] = f"/api/images/source/{idx}?thumb=1"
            p["source_url"] = f"/api/images/source/{idx}"
            out_ok = bool(p["output_path"]) and Path(p["output_path"]).exists()
            p["output_url"] = f"/api/images/output/{idx}?t={int(m.updated_at)}" if out_ok else ""
        return data

    def _require_manifest() -> ProjectManifest:
        if state.manifest is None:
            raise HTTPException(status_code=400, detail="请先打开一个漫画文件夹或压缩包。")
        return state.manifest

    def _ensure_not_running() -> None:
        if state.job_task and not state.job_task.done():
            raise HTTPException(status_code=409, detail="已有任务正在运行，请等待完成或先取消。")

    async def _run_job(kind: str, coro_factory) -> dict[str, Any]:
        _require_manifest()
        _ensure_not_running()
        state.cancel_event = asyncio.Event()
        state.job_info = {
            "running": True,
            "kind": kind,
            "stage": kind,
            "message": "任务启动中...",
            "current": 0,
            "total": 0,
            "step": 0,
            "max_step": 0,
            "error": "",
        }
        state.emit({"type": "job_started", "kind": kind})

        async def _runner() -> None:
            try:
                await coro_factory(state.cancel_event)
                state.emit({"type": "job_done", "kind": kind, "message": "任务已完成", "error": ""})
            except asyncio.CancelledError:
                state.emit({"type": "job_done", "kind": kind, "message": "任务已取消", "error": ""})
            except Exception as exc:
                state.emit({"type": "job_done", "kind": kind, "message": f"任务失败: {exc}", "error": str(exc)})

        state.job_task = asyncio.create_task(_runner())
        return {"ok": True, "kind": kind}

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        vlm = LocalVLMClient(
            base_url=state.config.llm_base_url,
            api_key=state.config.llm_api_key,
            model=state.config.llm_model,
        )
        comfy = ComfyUIClient(base_url=state.config.comfy_url)
        vlm_info, comfy_info = await asyncio.gather(vlm.probe(), comfy.probe())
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
        return {"llm": vlm_info, "comfy": safe_comfy}

    @app.get("/api/config")
    async def api_get_config() -> dict[str, Any]:
        return state.config.public_dict()

    @app.put("/api/config")
    async def api_put_config(payload: dict[str, Any]) -> dict[str, Any]:
        merged = state.config.model_dump()
        for key, value in payload.items():
            if key == "llm_api_key" and value == "***":
                continue
            if key in merged:
                merged[key] = value
        state.config = AppConfig.model_validate(merged)
        save_config(state.config)
        return state.config.public_dict()

    @app.get("/api/styles")
    async def api_styles() -> dict[str, Any]:
        return {"styles": [s.model_dump() for s in load_styles()]}

    @app.post("/api/projects/open")
    async def api_open_project(req: OpenProjectRequest) -> dict[str, Any]:
        _ensure_not_running()
        try:
            manifest = open_or_create_project(req.path, state.config.output_root)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state.manifest = manifest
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
        manifest = open_or_create_project(target, state.config.output_root)
        state.manifest = manifest
        return {"project": _serialize_manifest(manifest)}

    @app.get("/api/project")
    async def api_get_project() -> dict[str, Any]:
        return {"project": _serialize_manifest(state.manifest), "job": state.job_info}

    @app.put("/api/project/settings")
    async def api_update_project_settings(req: ProjectSettingsRequest) -> dict[str, Any]:
        m = _require_manifest()
        if req.style_preset is not None:
            m.style_preset = req.style_preset
        if req.custom_style is not None:
            m.custom_style = req.custom_style
        if req.casting_note is not None:
            m.casting_note = req.casting_note
        if req.bubble_policy is not None:
            m.bubble_policy = req.bubble_policy
        if req.series_bible is not None:
            m.series_bible = req.series_bible
        if req.use_first_output_as_ref is not None:
            m.use_first_output_as_ref = req.use_first_output_as_ref
        m.save()
        return {"project": _serialize_manifest(m)}

    @app.post("/api/project/reference-image")
    async def api_upload_ref(file: UploadFile = File(...)) -> dict[str, Any]:
        m = _require_manifest()
        ext = Path(file.filename or "ref.png").suffix.lower() or ".png"
        if ext not in SUPPORTED_IMAGE_EXTS:
            raise HTTPException(status_code=400, detail="仅支持图片格式参考图。")
        ref_path = Path(m.output_dir) / f"style_reference{ext}"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_bytes(await file.read())
        m.reference_image_path = str(ref_path)
        m.save()
        return {"project": _serialize_manifest(m)}

    @app.delete("/api/project/reference-image")
    async def api_clear_ref() -> dict[str, Any]:
        m = _require_manifest()
        m.reference_image_path = ""
        m.save()
        return {"project": _serialize_manifest(m)}

    @app.put("/api/project/pages/{index}/prompt")
    async def api_update_page_prompt(index: int, req: UpdatePromptRequest) -> dict[str, Any]:
        m = _require_manifest()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        page = m.pages[index]
        page.edit_prompt = req.edit_prompt.strip()
        if req.negative_prompt is not None:
            page.negative_prompt = req.negative_prompt.strip()
        if req.seed is not None:
            page.seed = req.seed
        if page.edit_prompt and page.status == "pending":
            page.status = "analyzed"
        m.save()
        return {"page": page.model_dump()}

    @app.post("/api/jobs/bible")
    async def api_job_bible(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(state.config, m, emit=state.emit)
        return await _run_job(
            "bible",
            lambda _cancel: pipe.generate_series_bible(req.page_indices or None),
        )

    @app.post("/api/jobs/analyze")
    async def api_job_analyze(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(state.config, m, emit=state.emit)
        return await _run_job(
            "analyze",
            lambda cancel: pipe.analyze_pages(
                req.page_indices or [0],
                cancel_event=cancel,
                auto_bible=req.auto_bible,
                force=req.force,
            ),
        )

    @app.post("/api/jobs/render")
    async def api_job_render(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(state.config, m, emit=state.emit)
        return await _run_job(
            "render",
            lambda cancel: pipe.render_pages(
                req.page_indices or [0],
                cancel_event=cancel,
                force=req.force,
            ),
        )

    @app.post("/api/jobs/auto")
    async def api_job_auto(req: JobRequest) -> dict[str, Any]:
        m = _require_manifest()
        pipe = MangaPipeline(state.config, m, emit=state.emit)
        return await _run_job(
            "auto",
            lambda cancel: pipe.auto_convert(
                req.page_indices or [0],
                cancel_event=cancel,
                auto_bible=req.auto_bible,
                force=req.force,
            ),
        )

    @app.post("/api/jobs/cancel")
    async def api_job_cancel() -> dict[str, Any]:
        if state.cancel_event:
            state.cancel_event.set()
        comfy = ComfyUIClient(base_url=state.config.comfy_url)
        probe = await comfy.probe()
        if probe["ok"]:
            await comfy.interrupt(probe["url"])
        return {"ok": True}

    @app.get("/api/jobs/status")
    async def api_job_status() -> dict[str, Any]:
        return state.job_info

    @app.get("/api/events")
    async def api_events() -> StreamingResponse:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        state._subscribers.append(queue)

        async def _gen():
            try:
                yield f"data: {json.dumps({'type': 'hello', 'job': state.job_info}, ensure_ascii=False)}\n\n"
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
    async def api_output_image(index: int) -> FileResponse:
        m = _require_manifest()
        if not (0 <= index < len(m.pages)):
            raise HTTPException(status_code=404, detail="Page index out of range.")
        out = m.pages[index].output_path
        if not out or not Path(out).exists():
            raise HTTPException(status_code=404, detail="Output image not generated yet.")
        return FileResponse(Path(out), media_type="image/png")

    @app.get("/api/images/reference")
    async def api_reference_image() -> FileResponse:
        m = _require_manifest()
        if not m.reference_image_path or not Path(m.reference_image_path).exists():
            raise HTTPException(status_code=404, detail="No reference image set.")
        return FileResponse(Path(m.reference_image_path))

    @app.get("/api/project/export-cbz")
    async def api_export_cbz() -> FileResponse:
        m = _require_manifest()
        try:
            cbz = export_project_cbz(m)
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
