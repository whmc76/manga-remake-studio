"""Core project manifest v2, whole-book pipeline, scene anchoring, and CBZ export."""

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
from pydantic import BaseModel, Field, model_validator

from .comfy_client import ComfyUIClient
from .config import AppConfig
from .llm_client import LocalVLMClient
from .memory import (
    NON_STORY_ROLES,
    BookMemory,
    PageRole,
    PanelDetail,
    detect_color_page,
    sanitize_negative_prompt,
)
from .panels import DetectedPanel, composite_panels_to_page, crop_panel, detect_manga_panels
from .router import infer_content_rating, is_cloud_refusal_error, resolve_route
from .styles import TextMode, get_style, migrate_bubble_policy_to_text_mode
from .translator import (
    BubbleItem,
    detect_language_from_texts,
    extract_and_translate_bubbles,
    languages_match,
    translate_existing_bubbles,
)
from .typesetter import render_typeset_page
from .workflows import (
    auto_select_models,
    build_custom_workflow,
    build_qwen21_workflow,
    build_qwen_edit_plus_workflow,
)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_ARCHIVE_EXTS = {".cbz", ".zip"}

PageStatus = Literal[
    "pending",
    "analyzing",
    "analyzed",
    "translating",
    "rendering",
    "done",
    "error",
]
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
    page_role: PageRole = "story"
    page_type: str = ""
    chapter_id: str = ""
    scene_id: str = ""
    scene_summary: str = ""
    dialogue_read: list[str] = Field(default_factory=list)
    panel_breakdown: list[PanelDetail] = Field(default_factory=list)
    color_decisions: dict[str, str] = Field(default_factory=dict)
    characters_present: list[str] = Field(default_factory=list)
    bubbles: list[BubbleItem] = Field(default_factory=list)
    edit_prompt: str = ""
    negative_prompt: str = ""
    clean_output_path: str = ""
    final_output_path: str = ""
    final_outputs: dict[str, str] = Field(default_factory=dict)
    output_path: str = ""  # Active displayed output path (kept in sync with final/clean).
    seed: int | None = None
    elapsed_vlm_s: float = 0.0
    elapsed_translate_s: float = 0.0
    elapsed_typeset_s: float = 0.0
    elapsed_comfy_s: float = 0.0
    error: str = ""

    def active_output_for(self, lang: str, text_mode: TextMode) -> str:
        """Return the best existing disk path for the requested language and mode."""
        if text_mode == TextMode.CLEAN_TEXTLESS:
            if self.clean_output_path and Path(self.clean_output_path).exists():
                return self.clean_output_path
        elif text_mode == TextMode.TRANSLATE_RETYPESET:
            cand = self.final_outputs.get(lang, "")
            if cand and Path(cand).exists():
                return cand
            if self.final_output_path and Path(self.final_output_path).exists():
                return self.final_output_path
            if self.clean_output_path and Path(self.clean_output_path).exists():
                return self.clean_output_path
        else:
            cand = self.final_outputs.get("original", "")
            if cand and Path(cand).exists():
                return cand
        if self.output_path and Path(self.output_path).exists():
            return self.output_path
        if self.clean_output_path and Path(self.clean_output_path).exists():
            return self.clean_output_path
        return ""


class ProjectManifest(BaseModel):
    schema_version: int = 2
    project_id: str
    name: str
    source_dir: str
    output_dir: str
    style_preset: str = "cinematic_live_action"
    custom_style: str = ""
    casting_note: str = ""
    target_language: str = "zh-CN"
    text_mode: TextMode = TextMode.TRANSLATE_RETYPESET
    book_memory: BookMemory = Field(default_factory=BookMemory)
    reference_image_path: str = ""
    use_scene_anchor_ref: bool = True
    scene_anchors: dict[str, str] = Field(default_factory=dict)
    character_anchors: dict[str, str] = Field(default_factory=dict)
    pages: list[PageRecord] = Field(default_factory=list)
    updated_at: float = Field(default_factory=time.time)

    @model_validator(mode="before")
    @classmethod
    def _migrate_v1(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        has_legacy_keys = any(
            k in data for k in ("bubble_policy", "series_bible", "use_first_output_as_ref")
        )
        raw_ver = data.get("schema_version")
        is_v1 = (raw_ver is not None and int(raw_ver) < 2) or has_legacy_keys
        if not is_v1:
            return data

        migrated = dict(data)
        migrated["schema_version"] = 2

        if "text_mode" not in migrated and "bubble_policy" in migrated:
            migrated["text_mode"] = migrate_bubble_policy_to_text_mode(
                migrated.pop("bubble_policy")
            ).value
        else:
            migrated.pop("bubble_policy", None)

        if "use_scene_anchor_ref" not in migrated and "use_first_output_as_ref" in migrated:
            migrated["use_scene_anchor_ref"] = bool(migrated.pop("use_first_output_as_ref"))
        else:
            migrated.pop("use_first_output_as_ref", None)

        legacy_bible = str(migrated.pop("series_bible", "") or "").strip()
        bm = migrated.get("book_memory")
        if not isinstance(bm, dict):
            bm = {}
        if legacy_bible and not str(bm.get("manual_notes", "")).strip():
            bm["manual_notes"] = legacy_bible
        migrated["book_memory"] = bm

        migrated_pages: list[Any] = []
        for p in migrated.get("pages") or []:
            if not isinstance(p, dict):
                migrated_pages.append(p)
                continue
            pd = dict(p)
            out_p = str(pd.get("output_path", "") or "")
            if out_p and not pd.get("final_output_path"):
                pd["final_output_path"] = out_p
            if not pd.get("page_role"):
                pt = str(pd.get("page_type", "") or "story").lower()
                pd["page_role"] = (
                    pt
                    if pt in ("cover", "frontispiece", "chapter_title", "story", "credits", "extra", "blank")
                    else "story"
                )
            migrated_pages.append(pd)
        migrated["pages"] = migrated_pages
        return migrated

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


def _is_portrait_anchor_candidate(panel_meta: PanelDetail | None) -> bool:
    """Prefer clear front/close-up/mid-shot single-character panels as character identity anchors."""
    if panel_meta is None:
        return False
    blob = f"{panel_meta.action} {' '.join(panel_meta.characters_and_outfits)} {panel_meta.edit_prompt}".lower()
    if any(bad in blob for bad in ("from behind", "rear view", "back turned", "extreme close-up of a female athlete's lower")):
        return False
    return any(
        good in blob
        for good in ("close-up", "medium shot", "mid-shot", "portrait", "face", "upper body")
    )


def _compose_anchor_bound_prompt(
    base_prompt: str,
    *,
    has_scene_anchor: bool,
    has_char_anchor: bool,
    same_role_as_image2: str = "",
) -> str:
    """Bind semantic roles of <image2>/<image3> explicitly so cross-scene anchors never leak old outfits."""
    notes: list[str] = []
    if has_scene_anchor and has_char_anchor:
        notes.append(
            "REFERENCE ANCHOR BINDING: Match <image2> ONLY for environment color grading, lighting, and ground/material texture; "
            "match <image3> ONLY for the character's facial identity, hair length/style, skin tone, and body proportions. "
            "Keep composition, pose, camera angle, and scene-specific clothing strictly from <image1> and this prompt."
        )
    elif same_role_as_image2 == "char":
        notes.append(
            "CHARACTER IDENTITY ANCHOR: Match <image2> ONLY for the returning character's face, hair length/style, skin tone, "
            "and body proportions — do NOT copy <image2>'s clothing, setting, or lighting! "
            "Keep composition, pose, outfit, and environment strictly from <image1> and this prompt."
        )
    elif has_scene_anchor or same_role_as_image2 == "scene":
        notes.append(
            "SCENE CONTINUITY ANCHOR: Match <image2> for consistent lighting, color grading, garment palette, and environment "
            "materials, while strictly preserving the exact layout, pose, and framing of <image1>."
        )
    if not notes:
        return base_prompt
    return f"{base_prompt.strip()}\n\n" + " ".join(notes)


def select_scene_anchor_page(
    manifest: ProjectManifest,
    target_page: PageRecord,
) -> PageRecord | None:
    """Pick an already-rendered story page in the EXACT same scene_id — never covers or other chapters."""
    if target_page.page_role in NON_STORY_ROLES:
        return None
    if not target_page.scene_id:
        return None

    for candidate in manifest.pages:
        if candidate.index == target_page.index:
            continue
        if candidate.page_role in NON_STORY_ROLES:
            continue
        if candidate.scene_id != target_page.scene_id:
            continue
        if (
            target_page.chapter_id
            and candidate.chapter_id
            and candidate.chapter_id != target_page.chapter_id
        ):
            continue
        # Prefer the clean textless render for anchor purity.
        anchor_file = candidate.clean_output_path or candidate.output_path
        if anchor_file and Path(anchor_file).exists():
            return candidate
    return None


def scan_manga_images(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Manga folder not found: {folder}")
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    ]
    if not files:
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
            if rec.clean_output_path and not Path(rec.clean_output_path).exists():
                rec.clean_output_path = ""
            if rec.final_output_path and not Path(rec.final_output_path).exists():
                rec.final_output_path = ""
            rec.final_outputs = {
                k: v for k, v in rec.final_outputs.items() if v and Path(v).exists()
            }
            if rec.output_path and not Path(rec.output_path).exists():
                rec.output_path = ""
            if not (rec.output_path or rec.clean_output_path or rec.final_output_path):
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


def export_project_cbz(manifest: ProjectManifest, lang: str | None = None) -> Path:
    """Package completed remade pages into a CBZ archive for the requested language or clean layer."""
    use_lang = lang or (
        "clean" if manifest.text_mode == TextMode.CLEAN_TEXTLESS else manifest.target_language
    )
    entries: list[Path] = []
    for page in manifest.pages:
        chosen = ""
        if use_lang == "clean":
            chosen = page.clean_output_path or page.output_path
        else:
            chosen = page.final_outputs.get(use_lang, "") or page.active_output_for(
                use_lang, manifest.text_mode
            )
        if chosen and Path(chosen).exists():
            entries.append(Path(chosen))

    if not entries:
        raise ValueError(f"No completed pages available to export for '{use_lang}'.")

    safe_name = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", manifest.name).strip("_") or "manga"
    safe_lang = re.sub(r"[^\w\-]+", "_", use_lang)
    cbz_path = Path(manifest.output_dir) / f"{safe_name}_{manifest.style_preset}_{safe_lang}.cbz"
    with zipfile.ZipFile(cbz_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for order, out_file in enumerate(entries, start=1):
            zf.write(out_file, arcname=f"{order:04d}_{out_file.name}")
    return cbz_path


def make_thumbnail(source_path: Path, cache_dir: Path, max_side: int = 240) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(
        f"{source_path}:{source_path.stat().st_mtime_ns}".encode("utf-8")
    ).hexdigest()[:16]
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
    """Orchestrates BookMemory understanding, contextual translation, Pillow typesetting, and ComfyUI rendering."""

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

    def _active_vlm_for(self, force_local: bool = False) -> LocalVLMClient:
        decision = resolve_route(
            self.config,
            self.manifest.book_memory.content_rating,
            purpose="vlm",
            force_local=force_local,
        )
        if decision.target == "cloud":
            return LocalVLMClient(
                base_url=self.config.cloud_llm_base_url,
                api_key=self.config.cloud_llm_api_key or "cloud",
                model=self.config.cloud_llm_model,
                max_image_side=self.config.llm_max_image_side,
                temperature=self.config.llm_temperature,
                timeout_seconds=self.config.llm_timeout_seconds,
            )
        return self.vlm

    def _emit_status(self, **payload: Any) -> None:
        self.emit(payload)

    def _validate_indices(self, indices: list[int]) -> list[int]:
        valid = [i for i in sorted(set(indices)) if 0 <= i < len(self.manifest.pages)]
        if not valid:
            raise ValueError("No valid pages selected.")
        return valid

    async def understand_book(
        self,
        page_indices: list[int] | None = None,
        cancel_event: asyncio.Event | None = None,
        force: bool = False,
    ) -> BookMemory:
        """Map-Reduce whole-book understanding with color-page discovery, chunked scanning, and checkpoints."""
        total_pages = len(self.manifest.pages)
        targets = (
            self._validate_indices(page_indices)
            if page_indices
            else list(range(total_pages))
        )

        # Detect all official full-color pages across the book so monochrome chapters inherit real palettes.
        color_pages: list[int] = []
        for pg in self.manifest.pages:
            try:
                is_color, _ratio = detect_color_page(Path(pg.source_path))
                if is_color:
                    color_pages.append(pg.index)
            except Exception:
                continue
        color_set = set(color_pages)
        self.manifest.book_memory.color_reference_pages = color_pages

        # When scanning a subset of pages, automatically pull in up to 4 unscanned color reference pages
        # (prioritizing leading covers/frontispieces + color pages inside/adjacent to the target range).
        if page_indices and color_pages:
            existing_scanned_now = set(self.manifest.book_memory.scanned_pages)
            leading = [i for i in color_pages if i < 2]
            t_min, t_max = min(targets), max(targets)
            nearby = sorted(
                (i for i in color_pages if i not in leading),
                key=lambda i: 0 if (t_min <= i <= t_max) else min(abs(i - t_min), abs(i - t_max)),
            )
            extra_candidates = leading + nearby
            target_set = set(targets)
            added: list[int] = []
            for cp in extra_candidates:
                if cp in target_set:
                    continue
                if cp in existing_scanned_now and not force:
                    continue
                added.append(cp)
                if len(added) >= 4:
                    break
            if added:
                targets = sorted(target_set | set(added))
                self._emit_status(
                    type="stage",
                    stage="understand",
                    current=0,
                    total=1,
                    message=f"自动发现并纳入彩页配色参考：{[i + 1 for i in added]}（全书共 {len(color_pages)} 张彩页）",
                )

        existing_scanned = set(self.manifest.book_memory.scanned_pages)
        to_scan = targets if force else [i for i in targets if i not in existing_scanned]

        chunk_size = max(1, self.config.understand_chunk_size)
        prev_state = ""

        if to_scan:
            total_chunks = (len(to_scan) + chunk_size - 1) // chunk_size
            for c_idx in range(total_chunks):
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError("Book understanding cancelled.")
                batch = to_scan[c_idx * chunk_size : (c_idx + 1) * chunk_size]
                chunk_pages = [
                    (
                        i,
                        Path(self.manifest.pages[i].source_path),
                        self.manifest.pages[i].filename,
                        i in color_set,
                    )
                    for i in batch
                ]
                self._emit_status(
                    type="stage",
                    stage="understand",
                    current=c_idx + 1,
                    total=total_chunks,
                    message=f"全片理解 Map 扫描批次 {c_idx + 1}/{total_chunks}（页 {batch[0] + 1}-{batch[-1] + 1}）...",
                )
                notes, prev_state = await self.vlm.scan_pages_chunk(
                    chunk_pages=chunk_pages,
                    total_pages=total_pages,
                    prev_chunk_state=prev_state,
                    max_side=self.config.understand_max_side,
                )
                self.manifest.book_memory.upsert_page_notes(notes)
                for n in notes:
                    pg = self.manifest.pages[n.page_index]
                    pg.page_role = n.page_role
                    pg.page_type = n.page_role
                self.manifest.save()
        else:
            self._emit_status(
                type="stage",
                stage="understand",
                current=1,
                total=1,
                message="复用已缓存的分页扫描笔记，直接执行 Reduce 汇总...",
            )

        self._emit_status(
            type="stage",
            stage="understand",
            current=1,
            total=1,
            message="正在执行 Reduce 汇总：生成章节隔离的 BookMemory、官方彩页配色与多语言术语表...",
        )
        all_notes = self.manifest.book_memory.page_notes
        memory = await self.vlm.synthesize_book_memory(
            page_notes=all_notes,
            manual_notes=self.manifest.book_memory.manual_notes,
            target_languages=["zh-CN", "en"],
        )
        memory.color_reference_pages = color_pages
        genre_blob = " ".join(c.genre_and_tone for c in memory.chapters)
        notes_blob = " ".join(
            f"{n.visible_environment} {' '.join(n.visible_outfits)} {n.beat_summary}"
            for n in memory.page_notes
        )
        memory.content_rating = infer_content_rating(
            book_title=f"{self.manifest.name} {memory.book_title}",
            genre_and_tone=genre_blob,
            page_notes_text=notes_blob,
            has_scanned_content=bool(memory.page_notes),
        )
        self.manifest.book_memory = memory

        # Propagate authoritative page_role and chapter_id to PageRecords.
        for pg in self.manifest.pages:
            note = memory.note_for_page(pg.index)
            if note:
                pg.page_role = note.page_role
                pg.page_type = note.page_role
            ch = memory.chapter_for_page(pg.index)
            if ch and pg.page_role not in NON_STORY_ROLES:
                pg.chapter_id = ch.chapter_id
            elif pg.page_role in NON_STORY_ROLES:
                pg.chapter_id = ""
        self.manifest.save()

        self._emit_status(
            type="memory_ready",
            book_memory=memory.model_dump(),
            message=(
                f"全片理解完成：{len(memory.chapters)} 个篇章，"
                f"{len(memory.scenes)} 个场景，"
                f"{len(memory.characters)} 位角色，"
                f"{len(memory.glossary)} 条术语。"
            ),
        )
        return memory

    async def analyze_pages(
        self,
        page_indices: list[int],
        cancel_event: asyncio.Event | None = None,
        auto_understand: bool = False,
        context_indices: list[int] | None = None,
        force: bool = False,
        extra_guidance: str = "",
    ) -> None:
        indices = self._validate_indices(page_indices)
        style = get_style(self.manifest.style_preset)

        if auto_understand and not self.manifest.book_memory.chapters:
            ctx_targets = context_indices if context_indices else indices
            await self.understand_book(ctx_targets, cancel_event=cancel_event, force=False)

        for pos, idx in enumerate(indices, start=1):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Analysis cancelled.")
            page = self.manifest.pages[idx]
            if page.edit_prompt and not force:
                self._emit_status(
                    type="page_skipped",
                    stage="analyze",
                    index=idx,
                    current=pos,
                    total=len(indices),
                    message=f"跳过已规划页面 {page.filename}",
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
                message=f"分镜规划第 {pos}/{len(indices)} 页：{page.filename}",
            )

            t0 = time.monotonic()
            try:
                src_path = Path(page.source_path)
                if not page.sha256:
                    page.sha256 = _sha256_file(src_path)

                ctx_slice = self.manifest.book_memory.build_context_slice(
                    idx,
                    self.manifest.pages,
                    window=self.config.context_window,
                )
                has_ref = bool(
                    self.manifest.reference_image_path or self.manifest.use_scene_anchor_ref
                )
                detected_panels = (
                    detect_manga_panels(src_path)
                    if (self.config.panel_by_panel and page.page_role not in NON_STORY_ROLES)
                    else []
                )
                active_vlm = self._active_vlm_for()
                try:
                    plan = await active_vlm.plan_page_edit(
                        page_path=src_path,
                        page_index=idx,
                        total_pages=len(self.manifest.pages),
                        style=style,
                        text_mode=self.manifest.text_mode,
                        context_slice=ctx_slice,
                        custom_style=self.manifest.custom_style,
                        has_style_ref=has_ref,
                        target_language=self.manifest.target_language,
                        extra_guidance=extra_guidance,
                        detected_panels=detected_panels if len(detected_panels) >= 2 else None,
                    )
                except Exception as exc:
                    if active_vlm is not self.vlm and is_cloud_refusal_error(exc):
                        self.manifest.book_memory.content_rating = "mature_ecchi"
                        self.manifest.save()
                        plan = await self.vlm.plan_page_edit(
                            page_path=src_path,
                            page_index=idx,
                            total_pages=len(self.manifest.pages),
                            style=style,
                            text_mode=self.manifest.text_mode,
                            context_slice=ctx_slice,
                            custom_style=self.manifest.custom_style,
                            has_style_ref=has_ref,
                            target_language=self.manifest.target_language,
                            extra_guidance=extra_guidance,
                            detected_panels=detected_panels if len(detected_panels) >= 2 else None,
                        )
                    else:
                        raise
                page.elapsed_vlm_s = round(time.monotonic() - t0, 2)
                page.page_role = plan.page_role
                page.page_type = plan.page_role
                page.chapter_id = plan.chapter_id
                page.scene_id = plan.scene_id
                page.dialogue_read = plan.dialogue_read
                page.panel_breakdown = plan.panel_breakdown
                page.color_decisions = plan.color_decisions
                page.scene_summary = plan.scene_summary
                page.characters_present = plan.characters_present
                page.edit_prompt = plan.edit_prompt
                page.negative_prompt = plan.negative_prompt
                page.status = (
                    "done"
                    if page.active_output_for(
                        self.manifest.target_language, self.manifest.text_mode
                    )
                    else "analyzed"
                )
                self.manifest.save()
                self._emit_status(
                    type="page_update",
                    stage="analyze",
                    index=idx,
                    status=page.status,
                    current=pos,
                    total=len(indices),
                    page_role=page.page_role,
                    scene_id=page.scene_id,
                    scene_summary=page.scene_summary,
                    panel_breakdown=[p.model_dump() for p in page.panel_breakdown],
                    dialogue_read=page.dialogue_read,
                    color_decisions=page.color_decisions,
                    edit_prompt=page.edit_prompt,
                    negative_prompt=page.negative_prompt,
                    elapsed_vlm_s=page.elapsed_vlm_s,
                    message=f"已完成分镜规划：{page.filename} [{page.scene_id or page.page_role}] ({page.elapsed_vlm_s}s)",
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
                    message=f"分镜规划失败 {page.filename}: {exc}",
                )

    async def translate_pages(
        self,
        page_indices: list[int],
        target_language: str | None = None,
        cancel_event: asyncio.Event | None = None,
        force: bool = False,
        auto_retypeset: bool = True,
    ) -> None:
        indices = self._validate_indices(page_indices)
        lang = target_language or self.manifest.target_language

        if self.manifest.text_mode in (
            TextMode.PRESERVE_ORIGINAL_BUBBLES,
            TextMode.CLEAN_TEXTLESS,
        ):
            self._emit_status(
                type="stage",
                stage="translate",
                current=len(indices),
                total=len(indices),
                message=f"当前排版模式为 {self.manifest.text_mode.value}，跳过气泡翻译阶段（0 次 LLM 调用）",
            )
            return

        for pos, idx in enumerate(indices, start=1):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Translation cancelled.")
            page = self.manifest.pages[idx]
            has_bubbles = bool(page.bubbles)
            all_translated = has_bubbles and (
                lang == "keep_original"
                or all(b.translations.get(lang) for b in page.bubbles if b.render)
            )
            if all_translated and not force:
                if (
                    auto_retypeset
                    and page.clean_output_path
                    and Path(page.clean_output_path).exists()
                ):
                    self.retypeset_page(idx, target_language=lang)
                self._emit_status(
                    type="page_skipped",
                    stage="translate",
                    index=idx,
                    current=pos,
                    total=len(indices),
                    message=f"跳过已翻译页面 {page.filename} ({lang})",
                )
                continue

            note = self.manifest.book_memory.note_for_page(idx)
            sample_texts: list[str] = []
            if has_bubbles:
                sample_texts.extend(b.source_text for b in page.bubbles)
            if page.dialogue_read:
                sample_texts.extend(page.dialogue_read)
            if note and note.dialogue_snippets:
                sample_texts.extend(note.dialogue_snippets)
            detected_src = detect_language_from_texts(
                sample_texts,
                fallback=self.manifest.book_memory.source_language,
            )
            same_lang = languages_match(detected_src, lang)

            if has_bubbles and same_lang and not force:
                for b in page.bubbles:
                    if b.source_text.strip():
                        b.translations[lang] = b.source_text.strip()
                page.elapsed_translate_s = 0.0
                self.manifest.save()
                if (
                    auto_retypeset
                    and page.clean_output_path
                    and Path(page.clean_output_path).exists()
                ):
                    self.retypeset_page(idx, target_language=lang)
                self._emit_status(
                    type="page_skipped",
                    stage="translate",
                    index=idx,
                    current=pos,
                    total=len(indices),
                    message=f"检测到源语言与目标语言一致（{detected_src}），零 LLM 调用直接复用：{page.filename}",
                )
                continue

            prev_status = page.status
            page.status = "translating"
            page.error = ""
            self.manifest.save()
            status_msg = (
                f"检测到源语言与目标语言一致（{detected_src}），跳过翻译仅定位气泡框：{page.filename}"
                if same_lang
                else f"翻译气泡第 {pos}/{len(indices)} 页：{page.filename} ({detected_src or 'auto'} -> {lang})"
            )
            self._emit_status(
                type="page_update",
                stage="translate",
                index=idx,
                status="translating",
                current=pos,
                total=len(indices),
                message=status_msg,
            )

            t0 = time.monotonic()
            try:
                ctx_slice = self.manifest.book_memory.build_context_slice(
                    idx,
                    self.manifest.pages,
                    window=self.config.context_window,
                )
                if has_bubbles and not force:
                    updated_bubbles = await translate_existing_bubbles(
                        self.vlm,
                        page.bubbles,
                        context_slice=ctx_slice,
                        target_language=lang,
                        detected_source_language=detected_src,
                    )
                else:
                    updated_bubbles = await extract_and_translate_bubbles(
                        self.vlm,
                        Path(page.source_path),
                        context_slice=ctx_slice,
                        target_language=lang,
                        detected_source_language=detected_src,
                    )

                page.bubbles = updated_bubbles
                page.elapsed_translate_s = round(time.monotonic() - t0, 2)
                page.status = prev_status if prev_status in ("analyzed", "done") else "analyzed"
                self.manifest.save()

                output_ready = False
                if (
                    auto_retypeset
                    and page.clean_output_path
                    and Path(page.clean_output_path).exists()
                ):
                    self.retypeset_page(idx, target_language=lang)
                    output_ready = True

                self._emit_status(
                    type="page_update",
                    stage="translate",
                    index=idx,
                    status=page.status,
                    current=pos,
                    total=len(indices),
                    bubbles=[b.model_dump() for b in page.bubbles],
                    elapsed_translate_s=page.elapsed_translate_s,
                    elapsed_typeset_s=page.elapsed_typeset_s,
                    output_ready=output_ready,
                    message=f"已完成翻译：{page.filename}（{len(page.bubbles)} 条气泡，{page.elapsed_translate_s}s）",
                )
            except asyncio.CancelledError:
                page.status = prev_status if prev_status != "translating" else "pending"
                self.manifest.save()
                raise
            except Exception as exc:
                page.status = "error"
                page.error = str(exc)
                self.manifest.save()
                self._emit_status(
                    type="page_update",
                    stage="translate",
                    index=idx,
                    status="error",
                    current=pos,
                    total=len(indices),
                    error=page.error,
                    message=f"翻译失败 {page.filename}: {exc}",
                )

    def retypeset_page(self, page_index: int, target_language: str | None = None) -> Path:
        """Pure CPU instant re-typesetting from clean base image + cached bubbles (zero GPU cost)."""
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        lang = target_language or self.manifest.target_language

        base_path_str = page.clean_output_path or page.source_path
        base_path = Path(base_path_str)
        if not base_path.exists():
            raise FileNotFoundError(f"Base image missing for retypeset: {base_path}")

        safe_lang = re.sub(r"[^\w\-]+", "_", lang) or "zh-CN"
        stem = Path(page.filename).stem
        out_file = Path(self.manifest.output_dir) / "pages_final" / safe_lang / f"{page_index:04d}_{stem}.png"

        t0 = time.monotonic()
        render_typeset_page(
            base_image_path=base_path,
            bubbles=page.bubbles,
            target_language=lang,
            output_path=out_file,
            custom_font_path=self.config.font_path,
        )
        page.elapsed_typeset_s = round(time.monotonic() - t0, 3)
        page.final_outputs[lang] = str(out_file)
        if lang == self.manifest.target_language:
            page.final_output_path = str(out_file)
            page.output_path = str(out_file)
        elif not page.output_path:
            page.output_path = str(out_file)
        if page.clean_output_path and Path(page.clean_output_path).exists():
            page.status = "done"
        self.manifest.save()
        return out_file

    async def render_pages(
        self,
        page_indices: list[int],
        cancel_event: asyncio.Event | None = None,
        force: bool = False,
    ) -> None:
        indices = self._validate_indices(page_indices)
        text_mode = self.manifest.text_mode
        lang = self.manifest.target_language

        # Fast-path: if every page already has a clean base and we're not forcing GPU rerender,
        # re-typeset on CPU without even probing ComfyUI!
        if text_mode == TextMode.TRANSLATE_RETYPESET and not force:
            needs_gpu = [
                i
                for i in indices
                if not (
                    self.manifest.pages[i].clean_output_path
                    and Path(self.manifest.pages[i].clean_output_path).exists()
                )
            ]
            if not needs_gpu:
                for pos, idx in enumerate(indices, start=1):
                    out_file = self.retypeset_page(idx, target_language=lang)
                    self._emit_status(
                        type="page_update",
                        stage="typeset",
                        index=idx,
                        status="done",
                        current=pos,
                        total=len(indices),
                        output_ready=True,
                        elapsed_typeset_s=self.manifest.pages[idx].elapsed_typeset_s,
                        message=f"无 GPU 即时重排：{self.manifest.pages[idx].filename} -> {out_file.parent.name} ({self.manifest.pages[idx].elapsed_typeset_s}s)",
                    )
                return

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

        # Phase 1 -> Phase 2 boundary: release LLM VRAM before handing GPU to ComfyUI batch.
        self._emit_status(
            type="stage",
            stage="vram_handoff",
            current=0,
            total=len(indices),
            message="释放 LLM 显存 -> 移交 ComfyUI 批量渲染...",
        )
        await self.vlm.unload_vram()

        clean_dir = Path(self.manifest.output_dir) / "pages_clean"
        orig_final_dir = Path(self.manifest.output_dir) / "pages_final" / "original"
        clean_dir.mkdir(parents=True, exist_ok=True)
        orig_final_dir.mkdir(parents=True, exist_ok=True)

        try:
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

                if (
                    text_mode in (TextMode.TRANSLATE_RETYPESET, TextMode.CLEAN_TEXTLESS)
                    and page.clean_output_path
                    and Path(page.clean_output_path).exists()
                    and not force
                ):
                    if text_mode == TextMode.TRANSLATE_RETYPESET:
                        self.retypeset_page(idx, target_language=lang)
                    self._emit_status(
                        type="page_skipped",
                        stage="render",
                        index=idx,
                        current=pos,
                        total=len(indices),
                        message=f"复用已有无字底图：{page.filename}",
                    )
                    continue

                if (
                    text_mode == TextMode.PRESERVE_ORIGINAL_BUBBLES
                    and page.final_outputs.get("original")
                    and Path(page.final_outputs["original"]).exists()
                    and not force
                ):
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
                    page.error = "Missing edit prompt; run page analysis first."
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

                    def _on_prog(pinfo: dict[str, Any]) -> None:
                        self._emit_status(
                            type="comfy_progress",
                            stage="render",
                            index=idx,
                            current=pos,
                            total=len(indices),
                            **pinfo,
                        )

                    def _build_wf(
                        prompt_text: str,
                        neg_text: str,
                        up_page: str,
                        up_ref: str | None,
                        item_seed: int,
                        prefix: str,
                        extra_refs: list[str] | None = None,
                    ) -> dict[str, Any]:
                        if use_custom:
                            if not self.config.custom_workflow_path:
                                raise ValueError("workflow_preset='custom' requires custom_workflow_path.")
                            return build_custom_workflow(
                                self.config.custom_workflow_path,
                                {
                                    "{{PROMPT}}": prompt_text,
                                    "{{NEGATIVE_PROMPT}}": neg_text,
                                    "{{IMAGE_1}}": up_page,
                                    "{{IMAGE_2}}": up_ref or "",
                                    "{{SEED}}": item_seed,
                                    "{{STEPS}}": self.config.steps,
                                    "{{CFG}}": self.config.cfg,
                                    "{{RESOLUTION}}": self.config.resolution,
                                },
                            )
                        if self.config.workflow_preset == "qwen_image_edit_plus":
                            assert models is not None
                            return build_qwen_edit_plus_workflow(
                                models=models,
                                prompt=prompt_text,
                                negative_prompt=neg_text,
                                page_image_name=up_page,
                                ref_image_name=up_ref,
                                seed=item_seed,
                                steps=self.config.steps,
                                cfg=self.config.cfg,
                                sampler_name=self.config.sampler_name,
                                scheduler=self.config.scheduler,
                                lora_strength=self.config.lora_strength,
                                filename_prefix=prefix,
                            )
                        assert models is not None
                        is_lightning = self.config.workflow_preset == "qwen_image_21_lightning"
                        steps = 4 if (is_lightning and self.config.steps == 20) else self.config.steps
                        cfg_val = 1.0 if (is_lightning and self.config.cfg in (2.8, 4.0)) else self.config.cfg
                        return build_qwen21_workflow(
                            models=models,
                            prompt=prompt_text,
                            negative_prompt=neg_text,
                            page_image_name=up_page,
                            ref_image_name=up_ref,
                            extra_ref_image_names=extra_refs,
                            seed=item_seed,
                            steps=steps,
                            cfg=cfg_val,
                            sampler_name=self.config.sampler_name,
                            scheduler=self.config.scheduler,
                            resolution=self.config.resolution,
                            use_lightning=is_lightning,
                            lora_strength=self.config.lora_strength,
                            cache_device=self.config.cache_device,
                            cache_dtype=self.config.cache_dtype,
                            use_cache_node=bool(probe["has_qwen21_cache"]),
                            filename_prefix=prefix,
                        )

                    detected_panels: list[DetectedPanel] = []
                    if (
                        self.config.panel_by_panel
                        and page.page_role not in NON_STORY_ROLES
                        and text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES
                    ):
                        detected_panels = detect_manga_panels(src_path)

                    if len(detected_panels) >= 2:
                        anchors_dir = Path(self.manifest.output_dir) / "anchors"
                        anchors_dir.mkdir(parents=True, exist_ok=True)
                        ch_prefix = page.chapter_id or "default"
                        lead_char_key = (
                            re.sub(r"[^\w\-]+", "_", page.characters_present[0].lower()).strip("_")
                            if page.characters_present
                            else "lead"
                        ) or "lead"
                        char_anchor_key = f"{ch_prefix}:{lead_char_key}"
                        uploaded_cache: dict[str, str] = {}

                        async def _upload_cached(local_path_str: str, remote_name: str) -> str | None:
                            if not local_path_str or not Path(local_path_str).exists():
                                return None
                            if local_path_str not in uploaded_cache:
                                uploaded_cache[local_path_str] = await self.comfy.upload_image(
                                    comfy_url, Path(local_path_str), remote_name
                                )
                            return uploaded_cache[local_path_str]

                        rendered_pairs: list[tuple[DetectedPanel, bytes]] = []
                        panel_anchors: dict[str, str] = {}
                        for p_i, dp in enumerate(detected_panels):
                            if cancel_event and cancel_event.is_set():
                                raise asyncio.CancelledError("Rendering cancelled.")
                            p_meta = (
                                page.panel_breakdown[p_i]
                                if p_i < len(page.panel_breakdown)
                                else None
                            )
                            p_prompt = (
                                p_meta.edit_prompt.strip()
                                if (p_meta and p_meta.edit_prompt.strip())
                                else page.edit_prompt
                            )
                            p_neg = (
                                sanitize_negative_prompt(page.negative_prompt, [p_meta])
                                if p_meta
                                else page.negative_prompt
                            )
                            p_crop = crop_panel(src_path, dp)
                            up_panel = await self.comfy.upload_image(
                                comfy_url,
                                p_crop,
                                f"panel_{self.manifest.project_id}_{idx:04d}_p{dp.panel_index}.png",
                            )
                            scene_key = ""
                            if p_meta:
                                raw_sk = f"{p_meta.indoor_or_outdoor}:{(p_meta.location or '').lower().split(',')[0].strip()}"
                                scene_key = re.sub(r"[^\w:\-]+", "_", raw_sk).strip("_")
                            global_scene_key = f"{ch_prefix}:{scene_key}" if scene_key else ""

                            scene_ref_up: str | None = None
                            char_ref_up: str | None = None
                            if self.manifest.use_scene_anchor_ref and not uploaded_ref_name:
                                if scene_key and scene_key in panel_anchors:
                                    scene_ref_up = panel_anchors[scene_key]
                                elif global_scene_key and global_scene_key in self.manifest.scene_anchors:
                                    s_slug = re.sub(r"[^\w]+", "_", global_scene_key).strip("_")
                                    scene_ref_up = await _upload_cached(
                                        self.manifest.scene_anchors[global_scene_key],
                                        f"sanchor_{self.manifest.project_id}_{s_slug}.png",
                                    )
                                if char_anchor_key in self.manifest.character_anchors:
                                    c_slug = re.sub(r"[^\w]+", "_", char_anchor_key).strip("_")
                                    char_ref_up = await _upload_cached(
                                        self.manifest.character_anchors[char_anchor_key],
                                        f"canchor_{self.manifest.project_id}_{c_slug}.png",
                                    )

                            active_ref = uploaded_ref_name
                            extra_refs: list[str] = []
                            same_role = ""
                            if not active_ref:
                                if scene_ref_up and char_ref_up and scene_ref_up != char_ref_up:
                                    active_ref = scene_ref_up
                                    extra_refs = [char_ref_up]
                                elif scene_ref_up:
                                    active_ref = scene_ref_up
                                    same_role = "scene"
                                elif char_ref_up:
                                    active_ref = char_ref_up
                                    same_role = "char"

                            bound_prompt = _compose_anchor_bound_prompt(
                                p_prompt,
                                has_scene_anchor=bool(scene_ref_up and not uploaded_ref_name),
                                has_char_anchor=bool(extra_refs),
                                same_role_as_image2=same_role,
                            )

                            self._emit_status(
                                type="page_update",
                                stage="render",
                                index=idx,
                                status="rendering",
                                current=pos,
                                total=len(indices),
                                message=f"ComfyUI 高清逐格渲染 {page.filename} · 第 {p_i + 1}/{len(detected_panels)} 格...",
                            )
                            p_bytes, _meta = await self.comfy.execute_workflow(
                                comfy_url,
                                _build_wf(
                                    bound_prompt,
                                    p_neg,
                                    up_panel,
                                    active_ref,
                                    seed + p_i,
                                    f"manga_remake/{self.manifest.project_id}_{idx:04d}_p{dp.panel_index}",
                                    extra_refs=extra_refs or None,
                                ),
                                on_progress=_on_prog,
                                cancel_event=cancel_event,
                            )
                            rendered_pairs.append((dp, p_bytes))

                            if scene_key and scene_key not in panel_anchors:
                                panel_anchors[scene_key] = await self.comfy.upload_image(
                                    comfy_url,
                                    p_bytes,
                                    f"panchor_{self.manifest.project_id}_{idx:04d}_p{dp.panel_index}.png",
                                )
                            if page.page_role not in NON_STORY_ROLES and global_scene_key:
                                if global_scene_key not in self.manifest.scene_anchors:
                                    s_slug = re.sub(r"[^\w]+", "_", global_scene_key).strip("_")
                                    s_file = anchors_dir / f"scene_{s_slug}.png"
                                    s_file.write_bytes(p_bytes)
                                    self.manifest.scene_anchors[global_scene_key] = str(s_file)
                                    if scene_key in panel_anchors:
                                        uploaded_cache[str(s_file)] = panel_anchors[scene_key]
                            if (
                                page.page_role not in NON_STORY_ROLES
                                and char_anchor_key not in self.manifest.character_anchors
                                and _is_portrait_anchor_candidate(p_meta)
                            ):
                                c_slug = re.sub(r"[^\w]+", "_", char_anchor_key).strip("_")
                                c_file = anchors_dir / f"char_{c_slug}.png"
                                c_file.write_bytes(p_bytes)
                                self.manifest.character_anchors[char_anchor_key] = str(c_file)
                                self.manifest.save()

                        stem = Path(page.filename).stem
                        clean_file = clean_dir / f"{idx:04d}_{stem}.png"
                        composite_panels_to_page(src_path, rendered_pairs, clean_file)
                        page.clean_output_path = str(clean_file)
                        if text_mode == TextMode.CLEAN_TEXTLESS:
                            page.output_path = str(clean_file)
                        else:
                            self.retypeset_page(idx, target_language=lang)
                    else:
                        uploaded_page = await self.comfy.upload_image(
                            comfy_url, src_path, f"page_{self.manifest.project_id}_{idx:04d}.png"
                        )
                        active_ref = uploaded_ref_name
                        if not active_ref and self.manifest.use_scene_anchor_ref:
                            anchor_page = select_scene_anchor_page(self.manifest, page)
                            if anchor_page is not None:
                                anchor_file = anchor_page.clean_output_path or anchor_page.output_path
                                active_ref = await self.comfy.upload_image(
                                    comfy_url,
                                    Path(anchor_file),
                                    f"anchor_{self.manifest.project_id}_{anchor_page.scene_id}.png",
                                )

                        img_bytes, _meta = await self.comfy.execute_workflow(
                            comfy_url,
                            _build_wf(
                                page.edit_prompt,
                                page.negative_prompt,
                                uploaded_page,
                                active_ref,
                                seed,
                                f"manga_remake/{self.manifest.project_id}_{idx:04d}",
                            ),
                            on_progress=_on_prog,
                            cancel_event=cancel_event,
                        )

                        stem = Path(page.filename).stem
                        if text_mode == TextMode.PRESERVE_ORIGINAL_BUBBLES:
                            out_file = orig_final_dir / f"{idx:04d}_{stem}.png"
                            tmp_file = out_file.with_suffix(".png.tmp")
                            tmp_file.write_bytes(img_bytes)
                            os.replace(tmp_file, out_file)
                            page.final_outputs["original"] = str(out_file)
                            page.final_output_path = str(out_file)
                            page.output_path = str(out_file)
                        else:
                            clean_file = clean_dir / f"{idx:04d}_{stem}.png"
                            tmp_file = clean_file.with_suffix(".png.tmp")
                            tmp_file.write_bytes(img_bytes)
                            os.replace(tmp_file, clean_file)
                            page.clean_output_path = str(clean_file)
                            if text_mode == TextMode.CLEAN_TEXTLESS:
                                page.output_path = str(clean_file)
                            else:
                                self.retypeset_page(idx, target_language=lang)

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
                        elapsed_typeset_s=page.elapsed_typeset_s,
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
        finally:
            # Phase 2 -> Phase 3 boundary: ALWAYS unload ComfyUI VRAM before returning GPU.
            await self.comfy.free_vram(comfy_url)
            self._emit_status(
                type="stage",
                stage="vram_handoff",
                current=len(indices),
                total=len(indices),
                message="ComfyUI 批量渲染完成，已通过 /free 卸载显存，交还 VLM 审核",
            )

    async def auto_convert(
        self,
        page_indices: list[int],
        cancel_event: asyncio.Event | None = None,
        auto_understand: bool = True,
        context_indices: list[int] | None = None,
        force: bool = False,
        extra_guidance: str = "",
    ) -> None:
        if auto_understand:
            ctx_targets = context_indices if context_indices else page_indices
            existing = set(self.manifest.book_memory.scanned_pages)
            missing = [i for i in ctx_targets if i not in existing]
            if missing or not self.manifest.book_memory.chapters:
                await self.understand_book(ctx_targets, cancel_event=cancel_event, force=False)

        await self.analyze_pages(
            page_indices,
            cancel_event=cancel_event,
            auto_understand=False,
            force=force,
        )
        if self.manifest.text_mode == TextMode.TRANSLATE_RETYPESET:
            await self.translate_pages(
                page_indices,
                target_language=self.manifest.target_language,
                cancel_event=cancel_event,
                force=force,
                auto_retypeset=False,
            )
        await self.render_pages(page_indices, cancel_event=cancel_event, force=force)
