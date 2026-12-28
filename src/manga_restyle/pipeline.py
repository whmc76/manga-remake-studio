"""Core project manifest, natural sorting, range parsing, and sequential pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import os
import random
import re
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Literal

from PIL import Image
from pydantic import BaseModel, Field

from .comfy_client import ComfyUIClient
from .config import AppConfig
from .llm_client import LocalVLMClient
from .styles import BubblePolicy, get_style
from .workflows import (
    auto_select_models,
    build_custom_workflow,
    build_qwen21_workflow,
    build_qwen_edit_plus_workflow,
)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_ARCHIVE_EXTS = {".cbz", ".zip"}

PageStatus = Literal["pending", "analyzing", "analyzed", "rendering", "done", "error"]
EventCallback = Callable[[dict[str, Any]], None]

_NAT_RE = re.compile(r"(\d+)")


def natural_sort_key(text: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in _NAT_RE.split(text)]


def parse_page_range(spec: str, total_pages: int) -> list[int]:
    """Parse 1-based page range specs like '1-3, 5, 10-12' into sorted 0-based indices."""
    cleaned = spec.strip()
    if not cleaned or cleaned.lower() == "all":
        return list(range(total_pages))
    if cleaned.lower() == "none":
        return []

    indices: set[int] = set()
    for part in cleaned.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            start_s, end_s = bounds[0].strip(), bounds[1].strip()
            if not start_s.isdigit() or not end_s.isdigit():
                raise ValueError(f"Invalid page range segment: '{tok}'")
            start, end = int(start_s), int(end_s)
            if start > end:
                start, end = end, start
            for p in range(start, end + 1):
                if 1 <= p <= total_pages:
                    indices.add(p - 1)
        else:
            if not tok.isdigit():
                raise ValueError(f"Invalid page number: '{tok}'")
            p = int(tok)
            if 1 <= p <= total_pages:
                indices.add(p - 1)
    return sorted(indices)


def slugify_project_name(source_path: Path) -> str:
    raw = source_path.stem if source_path.is_file() else source_path.name
    digest = hashlib.sha1(str(source_path.resolve()).encode("utf-8")).hexdigest()[:8]
    safe = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", raw).strip("_")[:48] or "manga"
    return f"{safe}_{digest}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PageRecord(BaseModel):
    index: int
    filename: str
    source_path: str
    sha256: str = ""
    width: int = 0
    height: int = 0
    status: PageStatus = "pending"
    page_type: str = ""
    scene_summary: str = ""
    characters_present: list[str] = Field(default_factory=list)
    edit_prompt: str = ""
    negative_prompt: str = ""
    output_path: str = ""
    seed: int | None = None
    elapsed_vlm_s: float = 0.0
    elapsed_comfy_s: float = 0.0
    error: str = ""


class ProjectManifest(BaseModel):
    schema_version: int = 1
    project_id: str
    name: str
    source_dir: str
    output_dir: str
    style_preset: str = "cinematic_live_action"
    custom_style: str = ""
    casting_note: str = ""
    bubble_policy: BubblePolicy = BubblePolicy.PRESERVE_BUBBLES
    series_bible: str = ""
    reference_image_path: str = ""
    use_first_output_as_ref: bool = False
    pages: list[PageRecord] = Field(default_factory=list)
    updated_at: float = Field(default_factory=time.time)

    @property
    def manifest_path(self) -> Path:
        return Path(self.output_dir) / "project_manifest.json"

    def save(self) -> None:
        self.updated_at = time.time()
        out = Path(self.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(
            self.model_dump_json(indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.manifest_path)

    @classmethod
    def load(cls, path: Path) -> "ProjectManifest":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def scan_manga_images(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Manga folder not found: {folder}")
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    ]
    if not files:
        # Check one level down if images live in a single nested folder
        files = [
            p
            for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
        ]
    files.sort(key=lambda p: natural_sort_key(str(p.relative_to(folder))))
    return files


def extract_archive(archive_path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_path = Path(info.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                continue
            if member_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            target = (dest_dir / member_path).resolve()
            if not str(target).startswith(str(dest_dir.resolve())):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                dst.write(src.read())
    return dest_dir


def open_or_create_project(source_path: str | Path, output_root: str | Path) -> ProjectManifest:
    """Open a manga folder or CBZ/ZIP archive and restore any existing project_manifest.json."""
    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source path does not exist: {src}")

    out_root = Path(output_root).expanduser().resolve()
    project_id = slugify_project_name(src)
    project_out = out_root / project_id

    if src.is_file() and src.suffix.lower() in SUPPORTED_ARCHIVE_EXTS:
        scan_dir = extract_archive(src, project_out / "source_extracted")
        display_name = src.stem
    elif src.is_dir():
        scan_dir = src
        display_name = src.name
    else:
        raise ValueError(f"Unsupported input path (must be a folder or .cbz/.zip): {src}")

    image_paths = scan_manga_images(scan_dir)
    if not image_paths:
        raise ValueError(f"No supported image files found in: {scan_dir}")

    manifest_file = project_out / "project_manifest.json"
    existing_by_name: dict[str, PageRecord] = {}
    base_manifest: ProjectManifest | None = None
    if manifest_file.exists():
        try:
            base_manifest = ProjectManifest.load(manifest_file)
            existing_by_name = {p.filename: p for p in base_manifest.pages}
        except Exception:
            base_manifest = None

    pages: list[PageRecord] = []
    for idx, img_path in enumerate(image_paths):
        rel_name = str(img_path.relative_to(scan_dir)).replace("\\", "/")
        prev = existing_by_name.get(rel_name)
        width, height = (prev.width, prev.height) if prev else (0, 0)
        if not width or not height:
            try:
                with Image.open(img_path) as im:
                    width, height = im.size
            except Exception:
                width, height = 0, 0

        if prev:
            rec = prev.model_copy(
                update={
                    "index": idx,
                    "source_path": str(img_path),
                    "width": width,
                    "height": height,
                }
            )
            if rec.output_path and not Path(rec.output_path).exists():
                rec.output_path = ""
                rec.status = "analyzed" if rec.edit_prompt else "pending"
        else:
            rec = PageRecord(
                index=idx,
                filename=rel_name,
                source_path=str(img_path),
                width=width,
                height=height,
            )
        pages.append(rec)

    if base_manifest:
        manifest = base_manifest.model_copy(
            update={
                "source_dir": str(scan_dir),
                "output_dir": str(project_out),
                "pages": pages,
            }
        )
    else:
        manifest = ProjectManifest(
            project_id=project_id,
            name=display_name,
            source_dir=str(scan_dir),
            output_dir=str(project_out),
            pages=pages,
        )
    manifest.save()
    return manifest


def export_project_cbz(manifest: ProjectManifest) -> Path:
    """Package all completed restyled pages into a CBZ archive in natural order."""
    done_pages = [
        p for p in manifest.pages if p.output_path and Path(p.output_path).exists()
    ]
    if not done_pages:
        raise ValueError("No completed restyled pages to export yet.")

    safe_name = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", manifest.name).strip("_") or "manga"
    cbz_path = Path(manifest.output_dir) / f"{safe_name}_{manifest.style_preset}.cbz"
    with zipfile.ZipFile(cbz_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for order, page in enumerate(done_pages, start=1):
            out_file = Path(page.output_path)
            zf.write(out_file, arcname=f"{order:04d}_{out_file.name}")
    return cbz_path


def make_thumbnail(source_path: Path, cache_dir: Path, max_side: int = 240) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{source_path}:{source_path.stat().st_mtime_ns}".encode("utf-8")).hexdigest()[:16]
    thumb = cache_dir / f"{key}.jpg"
    if thumb.exists():
        return thumb
    with Image.open(source_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        rgb.save(thumb, format="JPEG", quality=82)
    return thumb


class MangaPipeline:
    """Orchestrates sequential VLM analysis and ComfyUI rendering for a project."""

    def __init__(
        self,
        config: AppConfig,
        manifest: ProjectManifest,
        emit: EventCallback | None = None,
    ) -> None:
        self.config = config
        self.manifest = manifest
        self.emit = emit or (lambda _evt: None)
        self.vlm = LocalVLMClient(
            base_url=config.llm_base_url,
            api_key=config.llm_api_key,
            model=config.llm_model,
            max_image_side=config.llm_max_image_side,
            temperature=config.llm_temperature,
            timeout_seconds=config.llm_timeout_seconds,
        )
        self.comfy = ComfyUIClient(
            base_url=config.comfy_url,
            timeout_seconds=config.comfy_timeout_seconds,
        )

    def _emit_status(self, **payload: Any) -> None:
        self.emit(payload)

    def _validate_indices(self, indices: list[int]) -> list[int]:
        valid = [i for i in sorted(set(indices)) if 0 <= i < len(self.manifest.pages)]
        if not valid:
            raise ValueError("No valid pages selected.")
        return valid

    async def generate_series_bible(self, sample_indices: list[int] | None = None) -> str:
        style = get_style(self.manifest.style_preset)
        if sample_indices:
            picks = self._validate_indices(sample_indices)[:3]
        else:
            picks = list(range(min(3, len(self.manifest.pages))))
        paths = [Path(self.manifest.pages[i].source_path) for i in picks]
        self._emit_status(
            type="stage",
            stage="bible",
            message=f"正在用 VLM 分析 {len(paths)} 张样本页生成角色设定集...",
            current=0,
            total=len(paths),
        )
        bible = await self.vlm.build_series_bible(
            sample_image_paths=paths,
            style=style,
            custom_style=self.manifest.custom_style,
            casting_note=self.manifest.casting_note,
        )
        self.manifest.series_bible = bible.to_prompt_text()
        self.manifest.save()
        self._emit_status(
            type="bible_ready",
            series_bible=self.manifest.series_bible,
            message="角色设定集已生成。",
        )
        return self.manifest.series_bible

    async def analyze_pages(
        self,
        page_indices: list[int],
        cancel_event: asyncio.Event | None = None,
        auto_bible: bool = False,
        force: bool = False,
    ) -> None:
        indices = self._validate_indices(page_indices)
        style = get_style(self.manifest.style_preset)

        if auto_bible and not self.manifest.series_bible.strip():
            await self.generate_series_bible(indices[:3])

        prev_summary = ""
        for pos, idx in enumerate(indices, start=1):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Analysis cancelled.")
            page = self.manifest.pages[idx]
            if page.edit_prompt and not force:
                prev_summary = page.scene_summary or prev_summary
                self._emit_status(
                    type="page_skipped",
                    stage="analyze",
                    index=idx,
                    current=pos,
                    total=len(indices),
                    message=f"跳过已分析页面 {page.filename}",
                )
                continue

            page.status = "analyzing"
            page.error = ""
            self.manifest.save()
            self._emit_status(
                type="page_update",
                stage="analyze",
                index=idx,
                status="analyzing",
                current=pos,
                total=len(indices),
                message=f"VLM 分析第 {pos}/{len(indices)} 页：{page.filename}",
            )

            t0 = time.monotonic()
            try:
                src_path = Path(page.source_path)
                if not page.sha256:
                    page.sha256 = _sha256_file(src_path)
                plan = await self.vlm.plan_page_edit(
                    page_path=src_path,
                    page_index=idx,
                    total_pages=len(self.manifest.pages),
                    style=style,
                    bubble_policy=self.manifest.bubble_policy,
                    custom_style=self.manifest.custom_style,
                    series_bible_text=self.manifest.series_bible,
                    prev_summary=prev_summary,
                    has_style_ref=bool(
                        self.manifest.reference_image_path or self.manifest.use_first_output_as_ref
                    ),
                )
                page.elapsed_vlm_s = round(time.monotonic() - t0, 2)
                page.page_type = plan.page_type
                page.scene_summary = plan.scene_summary
                page.characters_present = plan.characters_present
                page.edit_prompt = plan.edit_prompt
                page.negative_prompt = plan.negative_prompt
                page.status = "done" if (page.output_path and Path(page.output_path).exists()) else "analyzed"
                prev_summary = plan.scene_summary
                self.manifest.save()
                self._emit_status(
                    type="page_update",
                    stage="analyze",
                    index=idx,
                    status=page.status,
                    current=pos,
                    total=len(indices),
                    scene_summary=page.scene_summary,
                    edit_prompt=page.edit_prompt,
                    negative_prompt=page.negative_prompt,
                    elapsed_vlm_s=page.elapsed_vlm_s,
                    message=f"已完成 VLM 规划：{page.filename} ({page.elapsed_vlm_s}s)",
                )
            except asyncio.CancelledError:
                page.status = "pending"
                self.manifest.save()
                raise
            except Exception as exc:
                page.status = "error"
                page.error = str(exc)
                self.manifest.save()
                self._emit_status(
                    type="page_update",
                    stage="analyze",
                    index=idx,
                    status="error",
                    current=pos,
                    total=len(indices),
                    error=page.error,
                    message=f"VLM 分析失败 {page.filename}: {exc}",
                )

    async def render_pages(
        self,
        page_indices: list[int],
        cancel_event: asyncio.Event | None = None,
        force: bool = False,
    ) -> None:
        indices = self._validate_indices(page_indices)
        probe = await self.comfy.probe()
        if not probe["ok"]:
            raise RuntimeError(f"ComfyUI unreachable: {probe['error']}")
        comfy_url = probe["url"]

        use_custom = self.config.workflow_preset == "custom"
        models = None
        if not use_custom:
            models = auto_select_models(probe["object_info"], self.config)
            if self.config.workflow_preset in ("qwen_image_21_lightning", "qwen_image_21_hq"):
                if not probe["has_qwen21_node"]:
                    raise RuntimeError(
                        "ComfyUI server does not provide the 'TextEncodeQwenImage21' node. "
                        "Upgrade ComfyUI to v0.48+ or switch workflow preset."
                    )

        pages_out_dir = Path(self.manifest.output_dir) / "pages"
        pages_out_dir.mkdir(parents=True, exist_ok=True)

        uploaded_ref_name: str | None = None
        if self.manifest.reference_image_path and Path(self.manifest.reference_image_path).exists():
            ref_p = Path(self.manifest.reference_image_path)
            uploaded_ref_name = await self.comfy.upload_image(
                comfy_url, ref_p, f"ref_{self.manifest.project_id}_{ref_p.name}"
            )

        for pos, idx in enumerate(indices, start=1):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Rendering cancelled.")
            page = self.manifest.pages[idx]
            if page.output_path and Path(page.output_path).exists() and not force:
                self._emit_status(
                    type="page_skipped",
                    stage="render",
                    index=idx,
                    current=pos,
                    total=len(indices),
                    message=f"跳过已完成渲染：{page.filename}",
                )
                continue
            if not page.edit_prompt.strip():
                page.status = "error"
                page.error = "Missing edit prompt; run VLM analysis first."
                self.manifest.save()
                self._emit_status(
                    type="page_update",
                    stage="render",
                    index=idx,
                    status="error",
                    current=pos,
                    total=len(indices),
                    error=page.error,
                )
                continue

            page.status = "rendering"
            page.error = ""
            self.manifest.save()
            self._emit_status(
                type="page_update",
                stage="render",
                index=idx,
                status="rendering",
                current=pos,
                total=len(indices),
                message=f"ComfyUI 渲染第 {pos}/{len(indices)} 页：{page.filename}",
            )

            t0 = time.monotonic()
            try:
                src_path = Path(page.source_path)
                uploaded_page = await self.comfy.upload_image(
                    comfy_url, src_path, f"page_{self.manifest.project_id}_{idx:04d}.png"
                )

                seed = (
                    page.seed
                    if page.seed is not None and self.config.seed_mode == "fixed"
                    else (
                        self.config.base_seed + idx
                        if self.config.seed_mode == "fixed"
                        else random.randint(1, 2**31 - 1)
                    )
                )
                page.seed = seed

                active_ref = uploaded_ref_name
                if not active_ref and self.manifest.use_first_output_as_ref:
                    first_done = next(
                        (
                            p
                            for p in self.manifest.pages
                            if p.index != idx and p.output_path and Path(p.output_path).exists()
                        ),
                        None,
                    )
                    if first_done:
                        active_ref = await self.comfy.upload_image(
                            comfy_url,
                            Path(first_done.output_path),
                            f"anchor_{self.manifest.project_id}.png",
                        )

                if use_custom:
                    if not self.config.custom_workflow_path:
                        raise ValueError("workflow_preset='custom' requires custom_workflow_path.")
                    workflow = build_custom_workflow(
                        self.config.custom_workflow_path,
                        {
                            "{{PROMPT}}": page.edit_prompt,
                            "{{NEGATIVE_PROMPT}}": page.negative_prompt,
                            "{{IMAGE_1}}": uploaded_page,
                            "{{IMAGE_2}}": active_ref or "",
                            "{{SEED}}": seed,
                            "{{STEPS}}": self.config.steps,
                            "{{CFG}}": self.config.cfg,
                            "{{RESOLUTION}}": self.config.resolution,
                        },
                    )
                elif self.config.workflow_preset == "qwen_image_edit_plus":
                    assert models is not None
                    workflow = build_qwen_edit_plus_workflow(
                        models=models,
                        prompt=page.edit_prompt,
                        negative_prompt=page.negative_prompt,
                        page_image_name=uploaded_page,
                        ref_image_name=active_ref,
                        seed=seed,
                        steps=self.config.steps,
                        cfg=self.config.cfg,
                        sampler_name=self.config.sampler_name,
                        scheduler=self.config.scheduler,
                        lora_strength=self.config.lora_strength,
                        filename_prefix=f"manga_restyle/{self.manifest.project_id}_{idx:04d}",
                    )
                else:
                    assert models is not None
                    is_lightning = self.config.workflow_preset == "qwen_image_21_lightning"
                    steps = self.config.steps if not is_lightning or self.config.steps != 20 else 4
                    cfg = self.config.cfg
                    workflow = build_qwen21_workflow(
                        models=models,
                        prompt=page.edit_prompt,
                        negative_prompt=page.negative_prompt,
                        page_image_name=uploaded_page,
                        ref_image_name=active_ref,
                        seed=seed,
                        steps=steps,
                        cfg=cfg,
                        sampler_name=self.config.sampler_name,
                        scheduler=self.config.scheduler,
                        resolution=self.config.resolution,
                        use_lightning=is_lightning,
                        lora_strength=self.config.lora_strength,
                        cache_device=self.config.cache_device,
                        cache_dtype=self.config.cache_dtype,
                        use_cache_node=bool(probe["has_qwen21_cache"]),
                        filename_prefix=f"manga_restyle/{self.manifest.project_id}_{idx:04d}",
                    )

                def _on_prog(pinfo: dict[str, Any]) -> None:
                    self._emit_status(
                        type="comfy_progress",
                        stage="render",
                        index=idx,
                        current=pos,
                        total=len(indices),
                        **pinfo,
                    )

                img_bytes, _meta = await self.comfy.execute_workflow(
                    comfy_url,
                    workflow,
                    on_progress=_on_prog,
                    cancel_event=cancel_event,
                )

                stem = Path(page.filename).stem
                out_file = pages_out_dir / f"{idx:04d}_{stem}.png"
                tmp_file = out_file.with_suffix(".png.tmp")
                tmp_file.write_bytes(img_bytes)
                os.replace(tmp_file, out_file)

                page.output_path = str(out_file)
                page.status = "done"
                page.elapsed_comfy_s = round(time.monotonic() - t0, 2)
                self.manifest.save()
                self._emit_status(
                    type="page_update",
                    stage="render",
                    index=idx,
                    status="done",
                    current=pos,
                    total=len(indices),
                    output_ready=True,
                    seed=page.seed,
                    elapsed_comfy_s=page.elapsed_comfy_s,
                    message=f"已完成重绘：{page.filename} ({page.elapsed_comfy_s}s)",
                )
            except asyncio.CancelledError:
                page.status = "analyzed" if page.edit_prompt else "pending"
                self.manifest.save()
                raise
            except Exception as exc:
                page.status = "error"
                page.error = str(exc)
                self.manifest.save()
                self._emit_status(
                    type="page_update",
                    stage="render",
                    index=idx,
                    status="error",
                    current=pos,
                    total=len(indices),
                    error=page.error,
                    message=f"渲染失败 {page.filename}: {exc}",
                )

    async def auto_convert(
        self,
        page_indices: list[int],
        cancel_event: asyncio.Event | None = None,
        auto_bible: bool = True,
        force: bool = False,
    ) -> None:
        await self.analyze_pages(
            page_indices, cancel_event=cancel_event, auto_bible=auto_bible, force=force
        )
        await self.render_pages(page_indices, cancel_event=cancel_event, force=force)
