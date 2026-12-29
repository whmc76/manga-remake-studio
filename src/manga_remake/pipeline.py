"""Core project manifest v2, whole-book pipeline, scene anchoring, and CBZ export."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Literal

import httpx
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from .comfy_client import ComfyUIClient
from .config import AppConfig
from .director import (
    GateReport,
    _panel_is_closeup,
    compile_panel_prompt,
    compute_panel_input_hash,
    extract_gender_tag as _extract_gender_tag,
    infer_backend_capabilities,
    is_scene_anchor_compatible,
    resolve_panel_character_anchor_key,
    validate_director_plan,
)
from .llm_client import LocalVLMClient, VLMContextOverflowError, VLMTruncatedError
from .memory import (
    NON_STORY_ROLES,
    UNDERSTANDING_VERSION,
    BookMemory,
    CharacterOverride,
    CharacterProfile,
    PageRole,
    PageScanNote,
    PanelArtifact,
    PanelAudit,
    PanelDetail,
    ReduceWindow,
    apply_panel_gender_negatives,
    detect_color_page,
    merge_reduce_windows,
    sanitize_negative_prompt,
    validate_understanding,
)
from .panels import DetectedPanel, composite_panels_to_page, crop_panel, detect_manga_panels
from .router import infer_content_rating, is_cloud_refusal_error, resolve_route
from .styles import TextMode, get_style, migrate_bubble_policy_to_text_mode
from .translator import (
    BubbleItem,
    detect_language_from_texts,
    detect_language_hint_from_name,
    extract_and_translate_bubbles,
    is_zh_variant_pair,
    languages_match,
    translate_existing_bubbles,
)
from .typesetter import composite_original_bubbles_from_source, render_typeset_page
from .workflows import (
    auto_select_models,
    build_custom_workflow,
    build_flux3_klein_workflow,
    build_noctq_workflow,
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


class PageCandidate(BaseModel):
    """One seed-distinct candidate render kept for quick user comparison and locking."""

    index: int
    seed: int
    clean_path: str = ""
    final_path: str = ""
    elapsed_s: float = 0.0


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
    panel_artifacts: dict[int, PanelArtifact] = Field(default_factory=dict)
    panel_audits: dict[int, PanelAudit] = Field(default_factory=dict)
    plan_revision: str = ""
    plan_memory_revision: str = ""
    render_memory_revision: str = ""
    color_decisions: dict[str, str] = Field(default_factory=dict)
    characters_present: list[str] = Field(default_factory=list)
    bubbles: list[BubbleItem] = Field(default_factory=list)
    bubble_boxes: list[list[float]] = Field(default_factory=list)
    bubbles_user_edited: bool = False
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
    locked: bool = False
    candidates: list[PageCandidate] = Field(default_factory=list)
    selected_candidate: int | None = None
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
    schema_version: int = 3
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
    scene_anchor_actors: dict[str, list[str]] = Field(default_factory=dict)
    character_anchors: dict[str, str] = Field(default_factory=dict)
    verified_scene_anchors: dict[str, str] = Field(default_factory=dict)
    verified_character_anchors: dict[str, str] = Field(default_factory=dict)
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
        if raw_ver is not None and int(raw_ver) >= 3 and not has_legacy_keys:
            return data

        migrated = dict(data)
        is_v1 = (raw_ver is not None and int(raw_ver) < 2) or has_legacy_keys
        migrated["schema_version"] = 3

        if not is_v1:
            return migrated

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
            "SCENE CONTINUITY ANCHOR: Match <image2> for EXACT consistent outdoor/indoor daylight exposure, "
            "brightness, color temperature, color grading, garment palette, and environment materials "
            "(do NOT darken an outdoor daylight scene into a dim indoor room!), while strictly preserving "
            "the exact layout, pose, and framing of <image1>."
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

    def _source_fingerprint(self) -> str:
        """Compute fast deterministic fingerprint across ordered filenames, sizes, and mtimes."""
        h = hashlib.sha256()
        for pg in self.manifest.pages:
            try:
                st = Path(pg.source_path).stat()
                sig = f"{pg.index}:{pg.filename}:{st.st_size}:{st.st_mtime_ns}\n"
            except OSError:
                sig = f"{pg.index}:{pg.filename}:missing\n"
            h.update(sig.encode("utf-8"))
        return h.hexdigest()[:24]

    def _checkpoint_root(self, fingerprint: str) -> Path:
        return Path(self.manifest.output_dir) / ".understanding" / fingerprint

    def _write_json_atomic(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _read_json_safe(self, path: Path) -> Any | None:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    async def _wait_for_external_gpu_lease(
        self,
        cancel_event: asyncio.Event | None = None,
        *,
        poll_interval_s: float = 5.0,
    ) -> None:
        """Cooperatively wait when local-inference (:30500) reports an active external GPU lease."""
        base_url = (self.config.llm_base_url or "").strip()
        if base_url and ":30500" not in base_url:
            return

        waited_since: float | None = None
        last_notice = 0.0
        while True:
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Cancelled while waiting for external GPU lease.")
            blocker: dict[str, Any] | None = None
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(1.5)) as client:
                    resp = await client.get("http://127.0.0.1:30500/gpu/status")
                    if resp.status_code == 200:
                        data = resp.json()
                        for item in data.get("active") or []:
                            if isinstance(item, dict) and not item.get("internal", False):
                                blocker = item
                                break
            except Exception:
                return

            if blocker is None:
                if waited_since is not None:
                    self._emit_status(
                        type="stage",
                        stage="gpu_wait",
                        message=f"外部 GPU 租约已释放（等待 {round(time.monotonic() - waited_since)}s），继续执行...",
                    )
                return

            now = time.monotonic()
            if waited_since is None:
                waited_since = now
            if (now - last_notice) >= 60.0 or last_notice == 0.0:
                last_notice = now
                owner = str(blocker.get("owner") or "external")
                resource = str(blocker.get("resource") or "gpu")
                self._emit_status(
                    type="stage",
                    stage="gpu_wait",
                    message=f"GPU 正被外部任务占用（{owner}/{resource}），等待其自动释放后继续...",
                )
            await asyncio.sleep(poll_interval_s)

    async def ensure_whole_book_understood(
        self,
        cancel_event: asyncio.Event | None = None,
        force: bool = False,
    ) -> BookMemory:
        """Authoritative gate: ensure whole-book understanding is complete before planning/rendering ANY page."""
        fp = self._source_fingerprint()
        bm = self.manifest.book_memory
        if not force and bm.is_understood(len(self.manifest.pages), fp):
            return bm
        return await self.understand_book(page_indices=None, cancel_event=cancel_event, force=force)

    async def _scan_compact_with_split(
        self,
        chunk_pages: list[tuple[int, Path, str, bool]],
        total_pages: int,
        prev_state: str,
        max_side: int,
    ) -> tuple[list[PageScanNote], str]:
        try:
            return await self.vlm.scan_pages_compact(
                chunk_pages=chunk_pages,
                total_pages=total_pages,
                prev_chunk_state=prev_state,
                max_side=max_side,
            )
        except (ValueError, VLMTruncatedError, VLMContextOverflowError) as exc:
            if len(chunk_pages) <= 1:
                # Final single-page fallback: escalate compact failure to deep single-page scan.
                self._emit_status(
                    type="warning",
                    stage="understand",
                    message=f"单页紧凑扫描页 {chunk_pages[0][0] + 1} 失败，自动回退精读：{exc}",
                )
                return await self.vlm.scan_pages_chunk(
                    chunk_pages=chunk_pages,
                    total_pages=total_pages,
                    prev_chunk_state=prev_state,
                    max_side=self.config.understand_max_side,
                )
            mid = len(chunk_pages) // 2
            self._emit_status(
                type="warning",
                stage="understand",
                message=f"紧凑扫描批次 {[c[0] + 1 for c in chunk_pages]} 自动二分重试：{exc}",
            )
            left_notes, prev_state = await self._scan_compact_with_split(
                chunk_pages[:mid], total_pages, prev_state, max_side
            )
            right_notes, prev_state = await self._scan_compact_with_split(
                chunk_pages[mid:], total_pages, prev_state, max_side
            )
            return left_notes + right_notes, prev_state

    async def _scan_deep_with_split(
        self,
        chunk_pages: list[tuple[int, Path, str, bool]],
        total_pages: int,
        prev_state: str,
        max_side: int,
        _single_retried: bool = False,
    ) -> tuple[list[PageScanNote], str]:
        try:
            return await self.vlm.scan_pages_chunk(
                chunk_pages=chunk_pages,
                total_pages=total_pages,
                prev_chunk_state=prev_state,
                max_side=max_side,
            )
        except (ValueError, VLMTruncatedError, VLMContextOverflowError, RuntimeError) as exc:
            err_low = str(exc).lower()
            is_retryable = isinstance(exc, (ValueError, VLMTruncatedError, VLMContextOverflowError)) or (
                "truncated" in err_low or "finish_reason" in err_low
            )
            if not is_retryable:
                raise
            if len(chunk_pages) <= 1:
                if _single_retried:
                    raise
                self._emit_status(
                    type="warning",
                    stage="understand",
                    message=f"精读单页 {chunk_pages[0][0] + 1} 失败，自动重试 1 次：{exc}",
                )
                return await self._scan_deep_with_split(
                    chunk_pages, total_pages, prev_state, max_side, _single_retried=True
                )
            mid = len(chunk_pages) // 2
            self._emit_status(
                type="warning",
                stage="understand",
                message=f"精读批次 {[c[0] + 1 for c in chunk_pages]} 自动二分重试：{exc}",
            )
            left_notes, prev_state = await self._scan_deep_with_split(
                chunk_pages[:mid], total_pages, prev_state, max_side
            )
            right_notes, prev_state = await self._scan_deep_with_split(
                chunk_pages[mid:], total_pages, prev_state, max_side
            )
            return left_notes + right_notes, prev_state

    async def _reduce_window_with_split(
        self,
        notes_by_idx: dict[int, PageScanNote],
        core_start: int,
        core_end: int,
        overlap: int,
        total_pages: int,
        boundary_context: str,
        manual_notes: str,
        _single_retried: bool = False,
    ) -> list[ReduceWindow]:
        win_start = max(0, core_start - overlap)
        win_end = min(total_pages - 1, core_end + overlap)
        win_notes = [notes_by_idx[i] for i in range(win_start, win_end + 1) if i in notes_by_idx]
        try:
            rw = await self.vlm.reduce_memory_window(
                win_notes,
                core_start=core_start,
                core_end=core_end,
                boundary_context=boundary_context,
                manual_notes=manual_notes,
                target_languages=["zh-CN", "en"],
            )
            return [rw]
        except (VLMTruncatedError, VLMContextOverflowError, ValueError) as exc:
            if core_end <= core_start:
                if _single_retried:
                    raise
                self._emit_status(
                    type="warning",
                    stage="understand",
                    message=f"Reduce 单页窗口 [{core_start + 1}] 失败，自动重试 1 次：{exc}",
                )
                return await self._reduce_window_with_split(
                    notes_by_idx, core_start, core_end, overlap, total_pages, boundary_context, manual_notes, _single_retried=True
                )
            mid = (core_start + core_end) // 2
            self._emit_status(
                type="warning",
                stage="understand",
                message=f"Reduce 窗口 [{core_start + 1}-{core_end + 1}] 自动二分重试：{exc}",
            )
            left = await self._reduce_window_with_split(
                notes_by_idx, core_start, mid, overlap, total_pages, boundary_context, manual_notes
            )
            tail = left[-1].tail_summary if left else boundary_context
            right = await self._reduce_window_with_split(
                notes_by_idx, mid + 1, core_end, overlap, total_pages, tail, manual_notes
            )
            return left + right

    async def understand_book(
        self,
        page_indices: list[int] | None = None,
        cancel_event: asyncio.Event | None = None,
        force: bool = False,
    ) -> BookMemory:
        """Scalable whole-book understanding: compact Map -> risk/color Deep Scan -> bounded windowed Reduce."""
        total_pages = len(self.manifest.pages)
        is_whole_book = page_indices is None
        targets = (
            list(range(total_pages))
            if is_whole_book
            else self._validate_indices(page_indices)
        )
        fp = self._source_fingerprint()
        cp_root = self._checkpoint_root(fp)
        map_dir = cp_root / "map"
        deep_dir = cp_root / "deep"
        reduce_dir = cp_root / "reduce"

        # Stage A: Discover all full-color pages across the book.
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

        # When explicitly scanning a subset (legacy/diagnostic), pull in up to 4 unscanned color refs.
        if not is_whole_book and color_pages:
            existing_scanned_now = set(self.manifest.book_memory.scanned_pages)
            leading = [i for i in color_pages if i < 2]
            t_min, t_max = min(targets), max(targets)
            nearby = sorted(
                (i for i in color_pages if i not in leading),
                key=lambda i: 0 if (t_min <= i <= t_max) else min(abs(i - t_min), abs(i - t_max)),
            )
            target_set = set(targets)
            added: list[int] = []
            for cp in leading + nearby:
                if cp in target_set or (cp in existing_scanned_now and not force):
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

        # Load any persisted per-page checkpoints matching this source fingerprint.
        if not force:
            restored_notes: list[PageScanNote] = []
            for d in (map_dir, deep_dir):
                if not d.exists():
                    continue
                for jf in sorted(d.glob("*.json")):
                    obj = self._read_json_safe(jf)
                    if isinstance(obj, dict):
                        try:
                            restored_notes.append(PageScanNote.model_validate(obj))
                        except Exception:
                            continue
            if restored_notes:
                self.manifest.book_memory.upsert_page_notes(restored_notes)

        notes_by_idx: dict[int, PageScanNote] = {
            n.page_index: n for n in self.manifest.book_memory.page_notes
        }

        def _commit_notes(new_notes: list[PageScanNote], target_dir: Path) -> None:
            for n in new_notes:
                self._write_json_atomic(target_dir / f"{n.page_index:06d}.json", n.model_dump())
                notes_by_idx[n.page_index] = n
                pg = self.manifest.pages[n.page_index]
                pg.page_role = n.page_role
                pg.page_type = n.page_role
            self.manifest.book_memory.upsert_page_notes(new_notes)
            self.manifest.save()

        # Stage B: Fast Compact Map on unscanned monochrome pages.
        prev_state = ""
        if is_whole_book:
            compact_todo = [
                i
                for i in targets
                if i not in color_set and (force or i not in notes_by_idx)
            ]
            compact_chunk = max(1, int(self.config.understand_compact_chunk_size))
            if compact_todo:
                total_c = (len(compact_todo) + compact_chunk - 1) // compact_chunk
                for c_idx in range(total_c):
                    if cancel_event and cancel_event.is_set():
                        raise asyncio.CancelledError("Book understanding cancelled.")
                    batch = compact_todo[c_idx * compact_chunk : (c_idx + 1) * compact_chunk]
                    chunk_pages = [
                        (i, Path(self.manifest.pages[i].source_path), self.manifest.pages[i].filename, False)
                        for i in batch
                    ]
                    self._emit_status(
                        type="stage",
                        stage="understand",
                        phase="compact_map",
                        scanned=len(notes_by_idx),
                        total_pages=total_pages,
                        current=c_idx + 1,
                        total=total_c,
                        complete=False,
                        message=f"全书紧凑扫描 {c_idx + 1}/{total_c}（页 {batch[0] + 1}-{batch[-1] + 1}，已存 {len(notes_by_idx)}/{total_pages}）...",
                    )
                    await self._wait_for_external_gpu_lease(cancel_event)
                    notes, prev_state = await self._scan_compact_with_split(
                        chunk_pages,
                        total_pages=total_pages,
                        prev_state=prev_state,
                        max_side=self.config.understand_compact_max_side,
                    )
                    _commit_notes(notes, map_dir)

            # Stage C: Selective Deep Scan ONLY for unscanned pages, official color pages,
            # and structural pages (cover / frontispiece / chapter_title).
            # Avoid re-scanning already-scanned monochrome story pages merely because a VLM
            # added broad review_flags (keeps 128+ page runs fast; flags stay preserved for Reduce/Plan).
            deep_todo = [
                i
                for i in targets
                if (
                    i not in notes_by_idx
                    or (i in color_set and notes_by_idx[i].scan_level != "deep")
                    or (
                        notes_by_idx[i].page_role in ("cover", "frontispiece", "chapter_title")
                        and notes_by_idx[i].scan_level != "deep"
                    )
                )
            ]
        else:
            deep_todo = targets if force else [i for i in targets if i not in notes_by_idx]

        deep_chunk = max(1, int(self.config.understand_chunk_size))
        if deep_todo:
            total_d = (len(deep_todo) + deep_chunk - 1) // deep_chunk
            for d_idx in range(total_d):
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError("Book understanding cancelled.")
                batch = deep_todo[d_idx * deep_chunk : (d_idx + 1) * deep_chunk]
                chunk_pages = [
                    (i, Path(self.manifest.pages[i].source_path), self.manifest.pages[i].filename, i in color_set)
                    for i in batch
                ]
                self._emit_status(
                    type="stage",
                    stage="understand",
                    phase="deep_map",
                    scanned=len(notes_by_idx),
                    total_pages=total_pages,
                    current=d_idx + 1,
                    total=total_d,
                    complete=False,
                    message=f"重点精读扫描 {d_idx + 1}/{total_d}（页 {batch[0] + 1}-{batch[-1] + 1}）...",
                )
                await self._wait_for_external_gpu_lease(cancel_event)
                notes, prev_state = await self._scan_deep_with_split(
                    chunk_pages,
                    total_pages=total_pages,
                    prev_state=prev_state,
                    max_side=self.config.understand_max_side,
                )
                _commit_notes(notes, deep_dir)
        elif not is_whole_book:
            self._emit_status(
                type="stage",
                stage="understand",
                current=1,
                total=1,
                message="复用已缓存的分页扫描笔记，直接执行归纳汇总...",
            )

        # Stage D: Bounded Windowed Reduce (O(N) bounded context — safe for 128 to 2000+ pages).
        manual_notes = self.manifest.book_memory.manual_notes
        prev_overrides = list(self.manifest.book_memory.character_overrides)
        win_size = max(1, int(self.config.understand_reduce_window))
        overlap = max(0, int(self.config.understand_reduce_overlap))
        active_indices = sorted(notes_by_idx) if is_whole_book else sorted(i for i in targets if i in notes_by_idx)

        if is_whole_book and total_pages > win_size:
            ranges = [
                (s, min(total_pages - 1, s + win_size - 1))
                for s in range(0, total_pages, win_size)
            ]
            windows: list[ReduceWindow] = []
            tail_ctx = ""
            for w_pos, (cs, ce) in enumerate(ranges, start=1):
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError("Book understanding cancelled.")
                win_start = max(0, cs - overlap)
                win_end = min(total_pages - 1, ce + overlap)
                hash_payload = {
                    "v": UNDERSTANDING_VERSION,
                    "cs": cs,
                    "ce": ce,
                    "manual": manual_notes,
                    "notes": [notes_by_idx[i].model_dump() for i in range(win_start, win_end + 1) if i in notes_by_idx],
                }
                w_hash = hashlib.sha256(
                    json.dumps(hash_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()[:16]
                cp_file = reduce_dir / f"w_{cs:06d}_{ce:06d}.json"
                cached_obj = None if force else self._read_json_safe(cp_file)
                if isinstance(cached_obj, dict) and cached_obj.get("input_hash") == w_hash:
                    try:
                        rw = ReduceWindow.model_validate(cached_obj)
                        windows.append(rw)
                        tail_ctx = rw.tail_summary or tail_ctx
                        continue
                    except Exception:
                        pass

                self._emit_status(
                    type="stage",
                    stage="understand",
                    phase="reduce",
                    scanned=len(notes_by_idx),
                    total_pages=total_pages,
                    current=w_pos,
                    total=len(ranges),
                    complete=False,
                    message=f"分层窗口归纳 {w_pos}/{len(ranges)}（核心页 {cs + 1}-{ce + 1}）...",
                )
                await self._wait_for_external_gpu_lease(cancel_event)
                sub_wins = await self._reduce_window_with_split(
                    notes_by_idx,
                    cs,
                    ce,
                    overlap,
                    total_pages,
                    tail_ctx,
                    manual_notes,
                )
                for sw in sub_wins:
                    sw.input_hash = w_hash
                if len(sub_wins) == 1:
                    self._write_json_atomic(cp_file, sub_wins[0].model_dump())
                windows.extend(sub_wins)
                tail_ctx = sub_wins[-1].tail_summary or tail_ctx

            all_notes = [notes_by_idx[i] for i in sorted(notes_by_idx)]
            memory = merge_reduce_windows(windows, all_notes, manual_notes=manual_notes)
        else:
            self._emit_status(
                type="stage",
                stage="understand",
                phase="reduce",
                scanned=len(notes_by_idx),
                total_pages=total_pages,
                current=1,
                total=1,
                complete=False,
                message="正在执行 Reduce 汇总：生成章节隔离的 BookMemory、官方彩页配色与多语言术语表...",
            )
            synth_notes = [notes_by_idx[i] for i in active_indices] if not is_whole_book else [notes_by_idx[i] for i in sorted(notes_by_idx)]
            memory = await self.vlm.synthesize_book_memory(
                page_notes=synth_notes,
                manual_notes=manual_notes,
                target_languages=["zh-CN", "en"],
            )
            memory.deep_scanned_pages = [n.page_index for n in memory.page_notes if n.scan_level == "deep"]

        # Stage E: Re-apply locked overrides, validate, stamp revision, and publish atomically.
        memory.character_overrides = prev_overrides
        unresolved_ov = memory.apply_overrides()
        if unresolved_ov:
            self._emit_status(
                type="warning",
                stage="understand",
                message=f"以下人工锁定覆盖未匹配到新 char_id，已保留待人工对齐：{unresolved_ov}",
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
        memory.understanding_version = UNDERSTANDING_VERSION
        memory.source_fingerprint = fp
        if is_whole_book:
            val_errors = validate_understanding(memory, total_pages)
            if val_errors:
                raise RuntimeError("Whole-book understanding validation failed: " + "; ".join(val_errors))
            memory.understanding_complete = True
        else:
            memory.understanding_complete = (
                len(set(n.page_index for n in memory.page_notes)) == total_pages
                and validate_understanding(memory, total_pages) == []
            )
        memory.understanding_revision = hashlib.sha256(
            f"{fp}:{UNDERSTANDING_VERSION}:{len(memory.chapters)}:{len(memory.characters)}:{manual_notes}".encode("utf-8")
        ).hexdigest()[:16]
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
            complete=memory.understanding_complete,
            message=(
                f"{'全书理解完成' if memory.understanding_complete else '局部理解完成'}："
                f"{len(memory.chapters)} 个篇章，"
                f"{len(memory.scenes)} 个场景，"
                f"{len(memory.characters)} 位角色，"
                f"{len(memory.glossary)} 条术语。"
            ),
        )
        return memory

    def _is_same_language_for_page(self, page: PageRecord, lang: str) -> tuple[bool, str]:
        note = self.manifest.book_memory.note_for_page(page.index)
        sample_texts: list[str] = []
        if page.bubbles:
            sample_texts.extend(b.source_text for b in page.bubbles if b.bubble_type != "sfx")
        if page.dialogue_read:
            sample_texts.extend(page.dialogue_read)
        if note and note.dialogue_snippets:
            sample_texts.extend(note.dialogue_snippets)
        detected_src = detect_language_from_texts(
            sample_texts,
            fallback=(
                self.manifest.book_memory.source_language
                or detect_language_hint_from_name(self.manifest.name)
            ),
        )
        same_lang = languages_match(detected_src, lang) or is_zh_variant_pair(detected_src, lang)
        return same_lang, detected_src

    def _apply_page_plan(self, page: PageRecord, plan: Any, elapsed_s: float) -> None:
        page.elapsed_vlm_s = round(elapsed_s, 2)
        page.page_role = plan.page_role
        page.page_type = plan.page_role
        page.chapter_id = plan.chapter_id
        page.scene_id = plan.scene_id
        page.dialogue_read = plan.dialogue_read
        page.bubble_boxes = list(getattr(plan, "bubble_boxes", []) or [])
        page.panel_breakdown = plan.panel_breakdown
        page.color_decisions = plan.color_decisions
        page.scene_summary = plan.scene_summary
        page.characters_present = plan.characters_present
        page.edit_prompt = plan.edit_prompt
        page.negative_prompt = plan.negative_prompt
        page.plan_memory_revision = self.manifest.book_memory.understanding_revision
        page.status = (
            "done"
            if page.active_output_for(
                self.manifest.target_language, self.manifest.text_mode
            )
            else "analyzed"
        )

    async def plan_whole_book(
        self,
        page_indices: list[int] | None = None,
        cancel_event: asyncio.Event | None = None,
        force: bool = False,
        extra_guidance: str = "",
        batch_size: int = 2,
    ) -> dict[str, Any]:
        """One-shot Map -> Reduce -> batched multi-page Director planning -> Pre-Render Gate summary."""
        targets = (
            self._validate_indices(page_indices)
            if page_indices
            else list(range(len(self.manifest.pages)))
        )
        await self.ensure_whole_book_understood(cancel_event=cancel_event, force=False)

        self._emit_status(
            type="stage",
            stage="plan_book",
            current=0,
            total=len(targets),
            message=f"全片导演方案：正在按每批 {max(1, batch_size)} 页批量生成 {len(targets)} 页分镜方案...",
        )
        await self.analyze_pages(
            targets,
            cancel_event=cancel_event,
            auto_understand=False,
            force=force,
            extra_guidance=extra_guidance,
            batch_size=batch_size,
        )

        gate_blocked: list[dict[str, Any]] = []
        planned_count = 0
        for idx in targets:
            pg = self.manifest.pages[idx]
            if not pg.edit_prompt.strip():
                continue
            planned_count += 1
            if pg.page_role not in NON_STORY_ROLES:
                report = self.validate_page_plan(idx)
                if not report.passed:
                    gate_blocked.append({"page_index": idx, "filename": pg.filename, "summary": report.summary_text()})

        self._emit_status(
            type="stage",
            stage="plan_book",
            current=planned_count,
            total=len(targets),
            message=(
                f"全片导演方案已完成：{planned_count}/{len(targets)} 页就绪"
                + (f"，{len(gate_blocked)} 页门禁待检查" if gate_blocked else "，全部通过门禁！")
            ),
        )
        return {
            "total": len(targets),
            "planned": planned_count,
            "gate_blocked": gate_blocked,
        }

    async def analyze_pages(
        self,
        page_indices: list[int],
        cancel_event: asyncio.Event | None = None,
        auto_understand: bool = False,
        context_indices: list[int] | None = None,
        force: bool = False,
        extra_guidance: str = "",
        batch_size: int = 2,
    ) -> None:
        indices = self._validate_indices(page_indices)
        style = get_style(self.manifest.style_preset)

        if auto_understand:
            await self.ensure_whole_book_understood(cancel_event=cancel_event, force=False)

        cur_rev = self.manifest.book_memory.understanding_revision
        to_plan: list[int] = []
        for pos, idx in enumerate(indices, start=1):
            page = self.manifest.pages[idx]
            if page.locked:
                self._emit_status(
                    type="page_skipped",
                    stage="analyze",
                    index=idx,
                    current=pos,
                    total=len(indices),
                    message=f"跳过已锁定页面 {page.filename} 🔒",
                )
                continue
            stale_plan = bool(cur_rev and page.plan_memory_revision and page.plan_memory_revision != cur_rev)
            if page.edit_prompt and not force and not stale_plan:
                self._emit_status(
                    type="page_skipped",
                    stage="analyze",
                    index=idx,
                    current=pos,
                    total=len(indices),
                    message=f"跳过已规划页面 {page.filename}",
                )
            else:
                to_plan.append(idx)

        if not to_plan:
            return

        effective_batch = max(1, int(batch_size))
        has_ref = bool(self.manifest.reference_image_path or self.manifest.use_scene_anchor_ref)
        pos_map = {idx: pos for pos, idx in enumerate(indices, start=1)}

        async def _plan_single_page(idx: int, *, _heal_guidance: str = "", _healed: bool = False) -> None:
            pos = pos_map[idx]
            page = self.manifest.pages[idx]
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
                message=f"分镜规划第 {pos}/{len(indices)} 页：{page.filename}{'（门禁自愈重试）' if _healed else ''}",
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
                detected_panels = (
                    detect_manga_panels(src_path)
                    if (self.config.panel_by_panel and page.page_role not in NON_STORY_ROLES)
                    else []
                )
                merged_guidance = "\n".join(
                    g for g in (extra_guidance.strip(), _heal_guidance.strip()) if g
                )
                await self._wait_for_external_gpu_lease(cancel_event)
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
                        extra_guidance=merged_guidance,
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
                            extra_guidance=merged_guidance,
                            detected_panels=detected_panels if len(detected_panels) >= 2 else None,
                        )
                    else:
                        raise
                self._apply_page_plan(page, plan, time.monotonic() - t0)
                if not _healed and page.page_role not in NON_STORY_ROLES and len(detected_panels) >= 2:
                    gate = self.validate_page_plan(idx)
                    if not gate.passed:
                        detail = "; ".join(
                            f"P{iss.panel_index or '-'}:{iss.code} expected={iss.expected} actual={iss.actual}"
                            for iss in gate.blocking_issues()
                        )
                        self._emit_status(
                            type="warning",
                            stage="analyze",
                            index=idx,
                            message=f"门禁检测到 {page.filename} 问题，自动自愈重规划：{gate.summary_text()}",
                        )
                        await _plan_single_page(
                            idx,
                            _heal_guidance=f"PREVIOUS PLAN FAILED PRE-RENDER GATE ({detail}). Fix every blocking issue strictly using registered BookMemory char_id/scene_id and exact panel_index list!",
                            _healed=True,
                        )
                        return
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
                page.error = str(exc).strip() or type(exc).__name__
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

        single_panel_queue: list[int] = []
        for idx in to_plan:
            pg = self.manifest.pages[idx]
            src_path = Path(pg.source_path)
            dps = (
                detect_manga_panels(src_path)
                if (self.config.panel_by_panel and pg.page_role not in NON_STORY_ROLES)
                else []
            )
            if len(dps) >= 2:
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError("Analysis cancelled.")
                # Multi-panel pages MUST use plan_page_edit with actual [Panel k Crop] images
                # so panel order and per-panel attributes never scramble.
                await _plan_single_page(idx)
            else:
                single_panel_queue.append(idx)

        for start in range(0, len(single_panel_queue), effective_batch):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Analysis cancelled.")
            chunk = single_panel_queue[start : start + effective_batch]
            if len(chunk) == 1:
                await _plan_single_page(chunk[0])
                continue

            batch_items: list[dict[str, Any]] = []
            for idx in chunk:
                pg = self.manifest.pages[idx]
                src_path = Path(pg.source_path)
                if not pg.sha256:
                    pg.sha256 = _sha256_file(src_path)
                pg.status = "analyzing"
                pg.error = ""
                ctx_slice = self.manifest.book_memory.build_context_slice(
                    idx,
                    self.manifest.pages,
                    window=self.config.context_window,
                )
                batch_items.append(
                    {
                        "page_index": idx,
                        "page_path": src_path,
                        "context_slice": ctx_slice,
                        "detected_panels": None,
                    }
                )
            self.manifest.save()
            self._emit_status(
                type="stage",
                stage="analyze",
                current=pos_map[chunk[0]],
                total=len(indices),
                message=f"批量规划分镜（页 {[i + 1 for i in chunk]}）...",
            )

            await self._wait_for_external_gpu_lease(cancel_event)
            t_batch = time.monotonic()
            plans_by_idx: dict[int, Any] = {}
            active_vlm = self._active_vlm_for()
            try:
                plans_by_idx = await active_vlm.plan_pages_batch(
                    batch_items,
                    total_pages=len(self.manifest.pages),
                    style=style,
                    text_mode=self.manifest.text_mode,
                    custom_style=self.manifest.custom_style,
                    has_style_ref=has_ref,
                    target_language=self.manifest.target_language,
                    extra_guidance=extra_guidance,
                )
            except asyncio.CancelledError:
                for idx in chunk:
                    self.manifest.pages[idx].status = "pending"
                self.manifest.save()
                raise
            except Exception as exc:
                if active_vlm is not self.vlm and is_cloud_refusal_error(exc):
                    self.manifest.book_memory.content_rating = "mature_ecchi"
                    self.manifest.save()
                    try:
                        plans_by_idx = await self.vlm.plan_pages_batch(
                            batch_items,
                            total_pages=len(self.manifest.pages),
                            style=style,
                            text_mode=self.manifest.text_mode,
                            custom_style=self.manifest.custom_style,
                            has_style_ref=has_ref,
                            target_language=self.manifest.target_language,
                            extra_guidance=extra_guidance,
                        )
                    except Exception as inner_exc:
                        self._emit_status(
                            type="warning",
                            stage="analyze",
                            message=f"批量规划降级为逐页规划：{inner_exc}",
                        )
                        plans_by_idx = {}
                else:
                    self._emit_status(
                        type="warning",
                        stage="analyze",
                        message=f"批量规划回退逐页规划（页 {[i + 1 for i in chunk]}）：{exc}",
                    )
                    plans_by_idx = {}

            batch_elapsed = time.monotonic() - t_batch
            per_page_elapsed = batch_elapsed / max(1, len(chunk))
            missing: list[int] = []
            for idx in chunk:
                plan = plans_by_idx.get(idx)
                if plan is None:
                    missing.append(idx)
                    continue
                page = self.manifest.pages[idx]
                self._apply_page_plan(page, plan, per_page_elapsed)
                if page.page_role not in NON_STORY_ROLES:
                    gate = self.validate_page_plan(idx)
                    if not gate.passed:
                        detail = "; ".join(
                            f"P{iss.panel_index or '-'}:{iss.code} expected={iss.expected} actual={iss.actual}"
                            for iss in gate.blocking_issues()
                        )
                        self._emit_status(
                            type="warning",
                            stage="analyze",
                            index=idx,
                            message=f"批量规划 {page.filename} 触发门禁，自动单页自愈：{gate.summary_text()}",
                        )
                        await _plan_single_page(
                            idx,
                            _heal_guidance=f"PREVIOUS PLAN FAILED PRE-RENDER GATE ({detail}). Fix every blocking issue strictly using registered BookMemory char_id/scene_id and exact panel_index list!",
                            _healed=True,
                        )
                        continue
                self.manifest.save()
                self._emit_status(
                    type="page_update",
                    stage="analyze",
                    index=idx,
                    status=page.status,
                    current=pos_map[idx],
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
                    message=f"批量完成分镜规划：{page.filename} [{page.scene_id or page.page_role}] (~{page.elapsed_vlm_s}s/页)",
                )

            for m_idx in missing:
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError("Analysis cancelled.")
                await _plan_single_page(m_idx)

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
            if page.locked:
                self._emit_status(
                    type="page_skipped",
                    stage="translate",
                    index=idx,
                    current=pos,
                    total=len(indices),
                    message=f"跳过已锁定页面 {page.filename} 🔒",
                )
                continue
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

            skip_translation, detected_src = self._is_same_language_for_page(page, lang)

            if skip_translation and not force:
                if has_bubbles:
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
                    message=f"检测到同语言（{detected_src} -> {lang}），跳过翻译与 OCR（0 次 LLM 调用），直接无损保留原气泡：{page.filename}",
                )
                continue

            prev_status = page.status
            page.status = "translating"
            page.error = ""
            self.manifest.save()
            status_msg = (
                f"检测到源语言与目标语言一致（{detected_src} -> {lang}），跳过翻译仅原样定位气泡框：{page.filename}"
                if skip_translation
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
                await self._wait_for_external_gpu_lease(cancel_event)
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
                page.error = str(exc).strip() or type(exc).__name__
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
        src_path = Path(page.source_path)
        panel_bboxes: list[list[int]] = []
        if src_path.exists():
            try:
                panel_bboxes = [list(dp.bbox) for dp in detect_manga_panels(src_path)]
            except Exception:
                panel_bboxes = []

        same_lang, _detected_src = self._is_same_language_for_page(page, lang)
        use_original_overlay = (
            same_lang
            and not page.bubbles_user_edited
            and src_path.exists()
            and base_path.resolve() != src_path.resolve()
        )
        pasted_count = 0
        if use_original_overlay:
            seed_boxes = page.bubble_boxes or [
                list(b.bbox) for b in page.bubbles if b.render and b.bubble_type != "sfx"
            ]
            _out, pasted_count = composite_original_bubbles_from_source(
                source_path=src_path,
                base_image_path=base_path,
                output_path=out_file,
                seed_boxes=seed_boxes or None,
            )

        if not use_original_overlay or (pasted_count == 0 and page.bubbles):
            render_typeset_page(
                base_image_path=base_path,
                bubbles=page.bubbles,
                target_language=lang,
                output_path=out_file,
                custom_font_path=self.config.font_path,
                source_image_path=src_path if src_path.exists() else None,
                panel_bboxes=panel_bboxes or None,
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
            if self.config.workflow_preset == "noctq_v4_hq":
                if not probe["has_qwen21_node"]:
                    raise RuntimeError(
                        "ComfyUI server does not provide the 'TextEncodeQwenImage21' node required by NoctQ_V4. "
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
        unloaded = await self.vlm.unload_vram()
        if not unloaded:
            self._emit_status(
                type="warning",
                stage="vram_handoff",
                message="警告：未能确认 LLM 显存已释放（unload_vram 返回 False）",
            )

        clean_dir = Path(self.manifest.output_dir) / "pages_clean"
        orig_final_dir = Path(self.manifest.output_dir) / "pages_final" / "original"
        clean_dir.mkdir(parents=True, exist_ok=True)
        orig_final_dir.mkdir(parents=True, exist_ok=True)
        panel_cache_dir = Path(self.manifest.output_dir) / "panels"
        panel_cache_dir.mkdir(parents=True, exist_ok=True)
        backend_caps = infer_backend_capabilities(self.config)
        comfy_freed = False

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

                if page.locked:
                    self._emit_status(
                        type="page_skipped",
                        stage="render",
                        index=idx,
                        current=pos,
                        total=len(indices),
                        message=f"跳过已锁定页面 {page.filename} 🔒",
                    )
                    continue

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
                        res_override: int | None = None,
                    ) -> dict[str, Any]:
                        eff_res = int(res_override) if res_override else int(self.config.resolution)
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
                                    "{{RESOLUTION}}": eff_res,
                                },
                            )
                        if self.config.workflow_preset == "flux3_klein":
                            assert models is not None
                            klein_steps = 16 if self.config.steps == 20 else self.config.steps
                            klein_cfg = 1.0 if self.config.cfg in (2.0, 2.8, 4.0) else self.config.cfg
                            return build_flux3_klein_workflow(
                                models=models,
                                prompt=prompt_text,
                                negative_prompt=neg_text,
                                page_image_name=up_page,
                                ref_image_name=up_ref,
                                extra_ref_image_names=extra_refs,
                                seed=item_seed,
                                steps=klein_steps,
                                cfg=klein_cfg,
                                sampler_name=self.config.sampler_name,
                                scheduler=self.config.scheduler,
                                resolution=eff_res,
                                lora_strength=self.config.lora_strength,
                                filename_prefix=prefix,
                            )
                        assert models is not None
                        return build_noctq_workflow(
                            models=models,
                            prompt=prompt_text,
                            negative_prompt=neg_text,
                            page_image_name=up_page,
                            ref_image_name=up_ref,
                            extra_ref_image_names=extra_refs,
                            seed=item_seed,
                            steps=self.config.steps,
                            cfg=self.config.cfg,
                            sampler_name=self.config.sampler_name,
                            scheduler=self.config.scheduler,
                            resolution=eff_res,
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
                        # Pre-Render Director Gate — block structurally invalid/conflicting plans before ANY GPU call.
                        gate = validate_director_plan(
                            self.manifest.book_memory,
                            page,
                            detected_panels,
                            backend=backend_caps,
                        )
                        if not gate.passed:
                            page.status = "error"
                            page.error = gate.summary_text()
                            self.manifest.save()
                            self._emit_status(
                                type="page_update",
                                stage="gate",
                                index=idx,
                                status="error",
                                current=pos,
                                total=len(indices),
                                error=page.error,
                                gate=gate.model_dump(),
                                message=f"导演门禁拦截 {page.filename}: {page.error}",
                            )
                            continue

                        anchors_dir = Path(self.manifest.output_dir) / "anchors"
                        anchors_dir.mkdir(parents=True, exist_ok=True)
                        page_panel_dir = panel_cache_dir / f"{idx:04d}_{Path(page.filename).stem}"
                        page_panel_dir.mkdir(parents=True, exist_ok=True)
                        ch_prefix = page.chapter_id or "default"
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
                        panel_anchor_actors: dict[str, list[str]] = {}
                        panel_anchor_meta: dict[str, PanelDetail | None] = {}
                        panel_anchor_bbox: dict[str, list[int]] = {}
                        src_sha = page.sha256 or _sha256_file(src_path)
                        page.sha256 = src_sha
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
                                else ""
                            )
                            if not p_prompt:
                                raise RuntimeError(f"Missing panel edit_prompt for panel {dp.panel_index}")
                            p_neg = (
                                sanitize_negative_prompt(page.negative_prompt, [p_meta])
                                if p_meta
                                else page.negative_prompt
                            )
                            p_neg = apply_panel_gender_negatives(p_neg, p_meta)
                            disabled_for_panel = set(gate.disabled_anchors.get(dp.panel_index, []))
                            panel_char_key = (
                                ""
                                if "character_anchor" in disabled_for_panel
                                else resolve_panel_character_anchor_key(
                                    ch_prefix, p_meta, self.manifest.book_memory
                                )
                            )
                            cur_actor_ids = [
                                a.char_id for a in (p_meta.actors if p_meta else []) if a.char_id
                            ]
                            p_crop = crop_panel(src_path, dp)
                            up_panel = await self.comfy.upload_image(
                                comfy_url,
                                p_crop,
                                f"panel_{self.manifest.project_id}_{idx:04d}_p{dp.panel_index}.png",
                            )
                            scene_key = ""
                            trans_kind = "start"
                            if p_meta:
                                trans_kind = str(p_meta.transition_from_prev or "start")
                                if p_meta.scene_id and p_meta.scene_id.strip():
                                    raw_sk = p_meta.scene_id.strip().lower()
                                elif p_meta.scene_group and p_meta.scene_group.strip():
                                    raw_sk = p_meta.scene_group.strip().lower()
                                else:
                                    raw_sk = f"{p_meta.indoor_or_outdoor}:{(p_meta.location or '').lower().split(',')[0].strip()}"
                                scene_key = re.sub(r"[^\w:\-]+", "_", raw_sk).strip("_")
                            global_scene_key = f"{ch_prefix}:{scene_key}" if scene_key else ""
                            allow_scene_anchor = trans_kind not in ("hard_scene_cut", "time_skip")

                            def _scene_anchor_safe(anchor_actors: list[str]) -> bool:
                                # Block scene anchor if it prominently contains a DIFFERENT character!
                                if not anchor_actors:
                                    return True
                                if not cur_actor_ids:
                                    return False
                                return bool(set(anchor_actors) & set(cur_actor_ids)) and set(anchor_actors) <= set(cur_actor_ids)

                            scene_ref_up: str | None = None
                            char_ref_up: str | None = None
                            anchor_hash_inputs: list[str] = []
                            if self.manifest.use_scene_anchor_ref and not uploaded_ref_name:
                                if allow_scene_anchor:
                                    if (
                                        scene_key
                                        and scene_key in panel_anchors
                                        and is_scene_anchor_compatible(
                                            panel_anchor_bbox.get(scene_key),
                                            list(dp.bbox),
                                            panel_anchor_meta.get(scene_key),
                                            p_meta,
                                            panel_anchor_actors.get(scene_key, []),
                                            cur_actor_ids,
                                        )
                                    ):
                                        scene_ref_up = panel_anchors[scene_key]
                                        anchor_hash_inputs.append(f"pscene:{scene_key}")
                                    elif (
                                        global_scene_key
                                        and global_scene_key in self.manifest.verified_scene_anchors
                                        and is_scene_anchor_compatible(
                                            None,
                                            list(dp.bbox),
                                            None,
                                            p_meta,
                                            self.manifest.scene_anchor_actors.get(global_scene_key, []),
                                            cur_actor_ids,
                                        )
                                    ):
                                        s_slug = re.sub(r"[^\w]+", "_", global_scene_key).strip("_")
                                        s_local = self.manifest.verified_scene_anchors[global_scene_key]
                                        scene_ref_up = await _upload_cached(
                                            s_local,
                                            f"sanchor_{self.manifest.project_id}_{s_slug}.png",
                                        )
                                        if scene_ref_up:
                                            anchor_hash_inputs.append(f"vscene:{global_scene_key}")
                                if (
                                    panel_char_key
                                    and panel_char_key in self.manifest.verified_character_anchors
                                ):
                                    c_slug = re.sub(r"[^\w]+", "_", panel_char_key).strip("_")
                                    c_local = self.manifest.verified_character_anchors[panel_char_key]
                                    char_ref_up = await _upload_cached(
                                        c_local,
                                        f"canchor_{self.manifest.project_id}_{c_slug}.png",
                                    )
                                    if char_ref_up:
                                        anchor_hash_inputs.append(f"vchar:{panel_char_key}")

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

                            bound_prompt = compile_panel_prompt(
                                p_prompt,
                                panel=p_meta,
                                memory=self.manifest.book_memory,
                                has_scene_anchor=bool(scene_ref_up and not uploaded_ref_name),
                                has_char_anchor=bool(extra_refs),
                                same_role_as_image2=same_role,
                                backend=backend_caps,
                                erase_sfx=(text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES),
                                style_id=self.manifest.style_preset,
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
                            await self._wait_for_external_gpu_lease(cancel_event)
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

                            # Persist individual panel PNG + PanelArtifact for zero-waste single-panel repair.
                            p_file = page_panel_dir / f"p{dp.panel_index:02d}.png"
                            p_tmp = p_file.with_suffix(".png.tmp")
                            p_tmp.write_bytes(p_bytes)
                            os.replace(p_tmp, p_file)
                            p_sha = hashlib.sha256(p_bytes).hexdigest()
                            in_hash = compute_panel_input_hash(
                                source_sha256=src_sha,
                                bbox=list(dp.bbox),
                                panel_prompt=bound_prompt,
                                negative_prompt=p_neg,
                                actor_ids=cur_actor_ids,
                                scene_id=(p_meta.scene_id or "") if p_meta else "",
                                anchor_hashes=anchor_hash_inputs,
                                workflow_preset=self.config.workflow_preset,
                                model_name=self.config.unet_name,
                                resolution=self.config.resolution,
                                steps=self.config.steps,
                                cfg=backend_caps.effective_cfg,
                                seed=seed + p_i,
                            )
                            page.panel_artifacts[dp.panel_index] = PanelArtifact(
                                panel_index=dp.panel_index,
                                image_path=str(p_file),
                                image_sha256=p_sha,
                                input_hash=in_hash,
                                seed=seed + p_i,
                                audit_status="pending",
                            )

                            # Track within-page scene continuity safely (non-closeup shots only).
                            if scene_key and scene_key not in panel_anchors and not _panel_is_closeup(p_meta):
                                panel_anchors[scene_key] = await self.comfy.upload_image(
                                    comfy_url,
                                    p_bytes,
                                    f"panchor_{self.manifest.project_id}_{idx:04d}_p{dp.panel_index}.png",
                                )
                                panel_anchor_actors[scene_key] = list(cur_actor_ids)
                                panel_anchor_meta[scene_key] = p_meta
                                panel_anchor_bbox[scene_key] = list(dp.bbox)
                            # Save candidate anchors ONLY (never auto-promote unaudited renders into verified_*_anchors!).
                            if page.page_role not in NON_STORY_ROLES and global_scene_key:
                                if global_scene_key not in self.manifest.scene_anchors:
                                    s_slug = re.sub(r"[^\w]+", "_", global_scene_key).strip("_")
                                    s_file = anchors_dir / f"scene_{s_slug}.png"
                                    s_file.write_bytes(p_bytes)
                                    self.manifest.scene_anchors[global_scene_key] = str(s_file)
                                    self.manifest.scene_anchor_actors[global_scene_key] = list(cur_actor_ids)
                            if (
                                page.page_role not in NON_STORY_ROLES
                                and panel_char_key
                                and panel_char_key not in self.manifest.character_anchors
                                and p_meta is not None
                                and len(p_meta.actors or p_meta.characters_in_panel) <= 1
                                and p_meta.subject_gender in ("female", "male", "unknown")
                                and _is_portrait_anchor_candidate(p_meta)
                            ):
                                c_slug = re.sub(r"[^\w]+", "_", panel_char_key).strip("_")
                                c_file = anchors_dir / f"char_{c_slug}.png"
                                c_file.write_bytes(p_bytes)
                                self.manifest.character_anchors[panel_char_key] = str(c_file)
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
                        # NEVER inject another entire multi-panel rendered page as <image2> on full-page renders:
                        # NoctQ_V4 splices <image2>'s VAE latents straight into the sequence and overwrites
                        # <image1>'s layout, fusing/severing limbs across pages and spreading dark exposure.
                        active_ref = uploaded_ref_name

                        full_res = (
                            max(self.config.resolution, self.config.full_page_resolution)
                            if page.page_role not in NON_STORY_ROLES
                            else self.config.resolution
                        )
                        full_prompt = compile_panel_prompt(
                            page.edit_prompt,
                            memory=self.manifest.book_memory,
                            has_scene_anchor=False,
                            backend=backend_caps,
                            erase_sfx=(text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES),
                            style_id=self.manifest.style_preset,
                        )
                        await self._wait_for_external_gpu_lease(cancel_event)
                        img_bytes, _meta = await self.comfy.execute_workflow(
                            comfy_url,
                            _build_wf(
                                full_prompt,
                                sanitize_negative_prompt(page.negative_prompt, page.panel_breakdown),
                                uploaded_page,
                                active_ref,
                                seed,
                                f"manga_remake/{self.manifest.project_id}_{idx:04d}",
                                res_override=full_res,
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
                    page.render_memory_revision = self.manifest.book_memory.understanding_revision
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
                    page.error = str(exc).strip() or type(exc).__name__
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
            # Phase 2 -> Phase 3 boundary: ALWAYS unload ComfyUI VRAM and report real result.
            comfy_freed = await self.comfy.free_vram(comfy_url)
            if comfy_freed:
                self._emit_status(
                    type="stage",
                    stage="vram_handoff",
                    current=len(indices),
                    total=len(indices),
                    message="ComfyUI 批量渲染完成，已通过 /free 卸载显存，交还 VLM 审核",
                )
            else:
                self._emit_status(
                    type="warning",
                    stage="vram_handoff",
                    current=len(indices),
                    total=len(indices),
                    message="警告：ComfyUI /free 卸载显存未确认成功（free_vram 返回 False）",
                )

    def update_character_override(
        self,
        char_id: str,
        fields: dict[str, Any],
        reason: str = "",
        locked: bool = True,
    ) -> CharacterProfile:
        """Persist a locked human/director character override and invalidate stale anchors."""
        profile = self.manifest.book_memory.character_by_id(char_id)
        if profile is None:
            raise KeyError(f"Unknown char_id: {char_id}")
        clean_fields = dict(fields)
        existing = next(
            (ov for ov in self.manifest.book_memory.character_overrides if ov.char_id == char_id),
            None,
        )
        if existing is not None:
            existing.fields.update(clean_fields)
            existing.reason = reason or existing.reason
            existing.locked = locked
        else:
            self.manifest.book_memory.character_overrides.append(
                CharacterOverride(
                    char_id=char_id,
                    fields=clean_fields,
                    reason=reason,
                    locked=locked,
                )
            )
        self.manifest.book_memory.apply_overrides()

        # Invalidate anchors belonging to this character when identity/gender/age changes.
        if set(clean_fields) & {"gender_and_pronouns", "gender_status", "life_stage", "appearance"}:
            suffix = f":{re.sub(r'[^\\w\\-]+', '_', char_id.lower()).strip('_')}"
            for store in (self.manifest.character_anchors, self.manifest.verified_character_anchors):
                for k in list(store):
                    if k.endswith(suffix):
                        store.pop(k, None)
            for pg in self.manifest.pages:
                if any(
                    a.char_id == char_id
                    for pm in pg.panel_breakdown
                    for a in pm.actors
                ):
                    pg.plan_revision = f"ov_{int(time.time() * 1000)}"
        self.manifest.save()
        return profile

    def update_panel_plan(
        self,
        page_index: int,
        panel_index: int,
        patch: dict[str, Any],
    ) -> PanelDetail:
        """Surgically patch one panel's plan fields inside the authoritative manifest."""
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        target = next((p for p in page.panel_breakdown if p.panel_index == panel_index), None)
        if target is None:
            raise KeyError(f"Panel {panel_index} not found on page {page_index}")
        allowed = {
            "scene_id",
            "actors",
            "location",
            "indoor_or_outdoor",
            "ground_material",
            "lighting",
            "characters_and_outfits",
            "characters_in_panel",
            "subject_gender",
            "action",
            "scene_group",
            "transition_from_prev",
            "continuity_note",
            "edit_prompt",
        }
        updated_data = target.model_dump()
        for k, v in patch.items():
            if k in allowed:
                updated_data[k] = v
        new_detail = PanelDetail.model_validate(updated_data)
        for i, p in enumerate(page.panel_breakdown):
            if p.panel_index == panel_index:
                page.panel_breakdown[i] = new_detail
                break
        page.plan_revision = f"p{panel_index}_{int(time.time() * 1000)}"
        self.manifest.save()
        return new_detail

    def validate_page_plan(self, page_index: int) -> GateReport:
        """Run the deterministic Pre-Render Director Gate for one page."""
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        layout = (
            detect_manga_panels(Path(page.source_path))
            if (self.config.panel_by_panel and page.page_role not in NON_STORY_ROLES)
            else []
        )
        return validate_director_plan(
            self.manifest.book_memory,
            page,
            layout,
            backend=infer_backend_capabilities(self.config),
        )

    async def audit_page_panels(
        self,
        page_index: int,
        panel_indices: list[int] | None = None,
    ) -> list[PanelAudit]:
        """Run structured VLM visual audit on persisted panel renders and promote passed anchors."""
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        src_path = Path(page.source_path)
        layout = detect_manga_panels(src_path)
        layout_by_idx = {dp.panel_index: dp for dp in layout}
        wanted = set(panel_indices) if panel_indices else set(page.panel_artifacts.keys())
        audits: list[PanelAudit] = []
        ch_prefix = page.chapter_id or "default"

        for p_idx in sorted(wanted):
            art = page.panel_artifacts.get(p_idx)
            dp = layout_by_idx.get(p_idx)
            if art is None or dp is None or not art.image_path or not Path(art.image_path).exists():
                continue
            p_meta = next((p for p in page.panel_breakdown if p.panel_index == p_idx), None)
            expected_facts = {
                "scene_id": p_meta.scene_id if p_meta else page.scene_id,
                "indoor_or_outdoor": p_meta.indoor_or_outdoor if p_meta else "unknown",
                "subject_gender": p_meta.subject_gender if p_meta else "unknown",
                "characters_in_panel": p_meta.characters_in_panel if p_meta else [],
                "actors": [a.model_dump() for a in (p_meta.actors if p_meta else [])],
                "action": p_meta.action if p_meta else "",
            }
            src_crop = crop_panel(src_path, dp)
            ren_bytes = Path(art.image_path).read_bytes()
            await self._wait_for_external_gpu_lease(cancel_event=None)
            audit = await self.vlm.critique_panel(
                source_crop=src_crop,
                rendered_crop=ren_bytes,
                expected_facts=expected_facts,
                panel_index=p_idx,
            )
            page.panel_audits[p_idx] = audit
            art.audit_status = (
                "passed"
                if audit.verdict == "pass"
                else ("failed" if audit.verdict == "fail" else "needs_review")
            )
            # Only audited-PASS panels may promote into verified anchors!
            if audit.verdict == "pass" and page.page_role not in NON_STORY_ROLES and p_meta is not None:
                c_key = resolve_panel_character_anchor_key(ch_prefix, p_meta, self.manifest.book_memory)
                if c_key and _is_portrait_anchor_candidate(p_meta):
                    self.manifest.verified_character_anchors[c_key] = art.image_path
                s_id = (p_meta.scene_id or p_meta.scene_group or "").strip().lower()
                if s_id:
                    gs_key = f"{ch_prefix}:{re.sub(r'[^\\w:\\-]+', '_', s_id).strip('_')}"
                    if gs_key not in self.manifest.verified_scene_anchors:
                        self.manifest.verified_scene_anchors[gs_key] = art.image_path
                        self.manifest.scene_anchor_actors[gs_key] = [
                            a.char_id for a in p_meta.actors if a.char_id
                        ]
            audits.append(audit)

        self.manifest.save()
        return audits

    async def repair_panels(
        self,
        page_index: int,
        panel_indices: list[int],
        cancel_event: asyncio.Event | None = None,
    ) -> Path:
        """Re-render ONLY the specified panel_indices and re-composite untouched panels on CPU."""
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        if self.manifest.text_mode == TextMode.PRESERVE_ORIGINAL_BUBBLES:
            raise ValueError("Single-panel repair is not supported in preserve_original_bubbles mode.")

        src_path = Path(page.source_path)
        detected_panels = detect_manga_panels(src_path)
        if len(detected_panels) < 2:
            raise ValueError("Page does not have multiple panels for single-panel repair.")

        backend_caps = infer_backend_capabilities(self.config)
        gate = validate_director_plan(self.manifest.book_memory, page, detected_panels, backend=backend_caps)
        if not gate.passed:
            raise ValueError(f"Pre-render gate blocked repair: {gate.summary_text()}")

        target_set = set(int(i) for i in panel_indices)
        # Ensure untouched panels exist on disk before submitting ANY GPU job!
        for dp in detected_panels:
            if dp.panel_index in target_set:
                continue
            art = page.panel_artifacts.get(dp.panel_index)
            if art is None or not art.image_path or not Path(art.image_path).exists():
                raise FileNotFoundError(
                    f"Cannot run single-panel repair: untouched panel {dp.panel_index} artifact missing."
                )

        probe = await self.comfy.probe()
        if not probe["ok"]:
            raise RuntimeError(f"ComfyUI unreachable: {probe['error']}")
        comfy_url = probe["url"]
        models = auto_select_models(probe["object_info"], self.config) if self.config.workflow_preset != "custom" else None

        await self.vlm.unload_vram()
        page_panel_dir = Path(self.manifest.output_dir) / "panels" / f"{page_index:04d}_{Path(page.filename).stem}"
        page_panel_dir.mkdir(parents=True, exist_ok=True)
        ch_prefix = page.chapter_id or "default"
        src_sha = page.sha256 or _sha256_file(src_path)
        meta_by_idx = {p.panel_index: p for p in page.panel_breakdown}
        base_seed = page.seed if page.seed is not None else (self.config.base_seed + page_index)

        try:
            all_pairs: list[tuple[DetectedPanel, bytes]] = []
            for p_i, dp in enumerate(detected_panels):
                if dp.panel_index not in target_set:
                    all_pairs.append((dp, Path(page.panel_artifacts[dp.panel_index].image_path).read_bytes()))
                    continue

                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError("Panel repair cancelled.")
                p_meta = meta_by_idx.get(dp.panel_index)
                p_prompt = (p_meta.edit_prompt.strip() if p_meta else "") or page.edit_prompt
                p_neg = sanitize_negative_prompt(page.negative_prompt, [p_meta]) if p_meta else page.negative_prompt
                p_neg = apply_panel_gender_negatives(p_neg, p_meta)
                disabled_for_panel = set(gate.disabled_anchors.get(dp.panel_index, []))
                panel_char_key = (
                    ""
                    if "character_anchor" in disabled_for_panel
                    else resolve_panel_character_anchor_key(ch_prefix, p_meta, self.manifest.book_memory)
                )
                active_ref: str | None = None
                if (
                    self.manifest.use_scene_anchor_ref
                    and panel_char_key
                    and panel_char_key in self.manifest.verified_character_anchors
                ):
                    c_path = Path(self.manifest.verified_character_anchors[panel_char_key])
                    if c_path.exists():
                        active_ref = await self.comfy.upload_image(
                            comfy_url, c_path, f"rchar_{self.manifest.project_id}_{dp.panel_index}.png"
                        )
                bound_prompt = compile_panel_prompt(
                    p_prompt,
                    panel=p_meta,
                    memory=self.manifest.book_memory,
                    has_scene_anchor=False,
                    has_char_anchor=False,
                    same_role_as_image2="char" if active_ref else "",
                    backend=backend_caps,
                    erase_sfx=(self.manifest.text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES),
                    style_id=self.manifest.style_preset,
                )
                p_crop = crop_panel(src_path, dp)
                up_panel = await self.comfy.upload_image(
                    comfy_url, p_crop, f"repair_{self.manifest.project_id}_{page_index:04d}_p{dp.panel_index}.png"
                )
                prev_art = page.panel_artifacts.get(dp.panel_index)
                next_repairs = (prev_art.repair_count + 1) if prev_art else 1
                item_seed = base_seed + p_i + next_repairs * 100
                prefix = f"manga_remake/repair_{self.manifest.project_id}_{page_index:04d}_p{dp.panel_index}"

                if self.config.workflow_preset == "flux3_klein":
                    assert models is not None
                    wf = build_flux3_klein_workflow(
                        models=models,
                        prompt=bound_prompt,
                        negative_prompt=p_neg,
                        page_image_name=up_panel,
                        ref_image_name=active_ref,
                        seed=item_seed,
                        steps=16 if self.config.steps == 20 else self.config.steps,
                        cfg=backend_caps.effective_cfg,
                        sampler_name=self.config.sampler_name,
                        scheduler=self.config.scheduler,
                        resolution=self.config.resolution,
                        lora_strength=self.config.lora_strength,
                        filename_prefix=prefix,
                    )
                else:
                    assert models is not None
                    wf = build_noctq_workflow(
                        models=models,
                        prompt=bound_prompt,
                        negative_prompt=p_neg,
                        page_image_name=up_panel,
                        ref_image_name=active_ref,
                        seed=item_seed,
                        steps=self.config.steps,
                        cfg=backend_caps.effective_cfg,
                        sampler_name=self.config.sampler_name,
                        scheduler=self.config.scheduler,
                        resolution=self.config.resolution,
                        lora_strength=self.config.lora_strength,
                        cache_device=self.config.cache_device,
                        cache_dtype=self.config.cache_dtype,
                        use_cache_node=bool(probe["has_qwen21_cache"]),
                        filename_prefix=prefix,
                    )

                await self._wait_for_external_gpu_lease(cancel_event)
                p_bytes, _meta = await self.comfy.execute_workflow(comfy_url, wf, cancel_event=cancel_event)
                p_file = page_panel_dir / f"p{dp.panel_index:02d}.png"
                p_tmp = p_file.with_suffix(".png.tmp")
                p_tmp.write_bytes(p_bytes)
                os.replace(p_tmp, p_file)
                page.panel_artifacts[dp.panel_index] = PanelArtifact(
                    panel_index=dp.panel_index,
                    image_path=str(p_file),
                    image_sha256=hashlib.sha256(p_bytes).hexdigest(),
                    input_hash=compute_panel_input_hash(
                        source_sha256=src_sha,
                        bbox=list(dp.bbox),
                        panel_prompt=bound_prompt,
                        negative_prompt=p_neg,
                        actor_ids=[a.char_id for a in (p_meta.actors if p_meta else []) if a.char_id],
                        scene_id=(p_meta.scene_id or "") if p_meta else "",
                        anchor_hashes=[panel_char_key] if active_ref else [],
                        workflow_preset=self.config.workflow_preset,
                        model_name=self.config.unet_name,
                        resolution=self.config.resolution,
                        steps=self.config.steps,
                        cfg=backend_caps.effective_cfg,
                        seed=item_seed,
                    ),
                    seed=item_seed,
                    audit_status="pending",
                    repair_count=next_repairs,
                )
                all_pairs.append((dp, p_bytes))

            clean_file = Path(self.manifest.output_dir) / "pages_clean" / f"{page_index:04d}_{Path(page.filename).stem}.png"
            clean_file.parent.mkdir(parents=True, exist_ok=True)
            composite_panels_to_page(src_path, all_pairs, clean_file)
            page.clean_output_path = str(clean_file)
            if self.manifest.text_mode == TextMode.CLEAN_TEXTLESS:
                page.output_path = str(clean_file)
                out_path = clean_file
            else:
                out_path = self.retypeset_page(page_index, target_language=self.manifest.target_language)
            page.status = "done"
            self.manifest.save()
            return out_path
        finally:
            await self.comfy.free_vram(comfy_url)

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
            await self.ensure_whole_book_understood(cancel_event=cancel_event, force=False)

        await self.analyze_pages(
            page_indices,
            cancel_event=cancel_event,
            auto_understand=False,
            force=force,
            extra_guidance=extra_guidance,
        )
        if self.manifest.text_mode == TextMode.TRANSLATE_RETYPESET:
            await self.translate_pages(
                page_indices,
                target_language=self.manifest.target_language,
                cancel_event=cancel_event,
                force=False,
                auto_retypeset=False,
            )
        await self.render_pages(page_indices, cancel_event=cancel_event, force=force)

    def set_page_locked(self, page_index: int, locked: bool) -> PageRecord:
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        page.locked = bool(locked)
        self.manifest.save()
        return page

    def _typeset_base_to_path(self, page_index: int, base_path: Path, out_file: Path, lang: str) -> None:
        page = self.manifest.pages[page_index]
        src_path = Path(page.source_path)
        panel_bboxes: list[list[int]] = []
        if src_path.exists():
            try:
                panel_bboxes = [list(dp.bbox) for dp in detect_manga_panels(src_path)]
            except Exception:
                panel_bboxes = []

        same_lang, _detected_src = self._is_same_language_for_page(page, lang)
        use_original_overlay = (
            same_lang
            and not page.bubbles_user_edited
            and src_path.exists()
            and base_path.resolve() != src_path.resolve()
        )
        pasted_count = 0
        if use_original_overlay:
            seed_boxes = page.bubble_boxes or [
                list(b.bbox) for b in page.bubbles if b.render and b.bubble_type != "sfx"
            ]
            _out, pasted_count = composite_original_bubbles_from_source(
                source_path=src_path,
                base_image_path=base_path,
                output_path=out_file,
                seed_boxes=seed_boxes or None,
            )

        if not use_original_overlay or (pasted_count == 0 and page.bubbles):
            render_typeset_page(
                base_image_path=base_path,
                bubbles=page.bubbles,
                target_language=lang,
                output_path=out_file,
                custom_font_path=self.config.font_path,
                source_image_path=src_path if src_path.exists() else None,
                panel_bboxes=panel_bboxes or None,
            )

    def select_page_candidate(
        self,
        page_index: int,
        candidate_index: int,
        *,
        lock_after: bool = False,
    ) -> PageRecord:
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        cand = next((c for c in page.candidates if c.index == candidate_index), None)
        if cand is None:
            raise KeyError(f"Candidate {candidate_index} not found on page {page_index}")

        lang = self.manifest.target_language
        safe_lang = re.sub(r"[^\w\-]+", "_", lang) or "zh-CN"
        stem = Path(page.filename).stem
        out_root = Path(self.manifest.output_dir)

        if cand.clean_path and Path(cand.clean_path).exists():
            dst_clean = out_root / "pages_clean" / f"{page_index:04d}_{stem}.png"
            dst_clean.parent.mkdir(parents=True, exist_ok=True)
            tmp_c = dst_clean.with_suffix(".png.tmp")
            shutil.copyfile(cand.clean_path, tmp_c)
            os.replace(tmp_c, dst_clean)
            page.clean_output_path = str(dst_clean)

        if cand.final_path and Path(cand.final_path).exists():
            dst_final = out_root / "pages_final" / safe_lang / f"{page_index:04d}_{stem}.png"
            dst_final.parent.mkdir(parents=True, exist_ok=True)
            tmp_f = dst_final.with_suffix(".png.tmp")
            shutil.copyfile(cand.final_path, tmp_f)
            os.replace(tmp_f, dst_final)
            page.final_outputs[lang] = str(dst_final)
            page.final_output_path = str(dst_final)
            page.output_path = str(dst_final)
        elif page.clean_output_path:
            page.output_path = page.clean_output_path

        page.seed = cand.seed
        page.selected_candidate = candidate_index
        page.status = "done"
        page.error = ""
        if lock_after:
            page.locked = True
        self.manifest.save()
        return page

    async def render_page_candidates(
        self,
        page_index: int,
        count: int = 4,
        cancel_event: asyncio.Event | None = None,
    ) -> list[PageCandidate]:
        """Generate N seed-distinct candidates for one page without clobbering existing output."""
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        if page.locked:
            raise ValueError("当前页面已锁定，请先解锁再抽卡。")
        if not page.edit_prompt.strip():
            raise ValueError("当前页面尚未规划提示词，请先规划后再抽候选。")

        n = max(1, min(8, int(count)))
        text_mode = self.manifest.text_mode
        lang = self.manifest.target_language
        safe_lang = re.sub(r"[^\w\-]+", "_", lang) or "zh-CN"
        stem = Path(page.filename).stem
        src_path = Path(page.source_path)

        probe = await self.comfy.probe()
        if not probe["ok"]:
            raise RuntimeError(f"ComfyUI unreachable: {probe['error']}")
        comfy_url = probe["url"]
        use_custom = self.config.workflow_preset == "custom"
        models = None if use_custom else auto_select_models(probe["object_info"], self.config)

        await self.vlm.unload_vram()
        cand_dir = Path(self.manifest.output_dir) / "pages_candidates" / f"{page_index:04d}_{stem}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        backend_caps = infer_backend_capabilities(self.config)
        detected_panels: list[DetectedPanel] = []
        if (
            self.config.panel_by_panel
            and page.page_role not in NON_STORY_ROLES
            and text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES
        ):
            detected_panels = detect_manga_panels(src_path)

        # Advance seed base when re-rolling so every 4-card roll explores fresh seeds.
        if page.candidates:
            base_seed = max(c.seed for c in page.candidates) + 17
        elif page.seed is not None:
            base_seed = int(page.seed)
        else:
            base_seed = int(self.config.base_seed) + page_index * 100

        def _build_wf_cand(
            prompt_text: str,
            neg_text: str,
            up_page: str,
            item_seed: int,
            prefix: str,
            res_val: int,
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
                        "{{IMAGE_2}}": "",
                        "{{SEED}}": item_seed,
                        "{{STEPS}}": self.config.steps,
                        "{{CFG}}": self.config.cfg,
                        "{{RESOLUTION}}": res_val,
                    },
                )
            if self.config.workflow_preset == "flux3_klein":
                assert models is not None
                klein_steps = 16 if self.config.steps == 20 else self.config.steps
                klein_cfg = 1.0 if self.config.cfg in (2.0, 2.8, 4.0) else self.config.cfg
                return build_flux3_klein_workflow(
                    models=models,
                    prompt=prompt_text,
                    negative_prompt=neg_text,
                    page_image_name=up_page,
                    ref_image_name=None,
                    seed=item_seed,
                    steps=klein_steps,
                    cfg=klein_cfg,
                    sampler_name=self.config.sampler_name,
                    scheduler=self.config.scheduler,
                    resolution=res_val,
                    lora_strength=self.config.lora_strength,
                    filename_prefix=prefix,
                )
            assert models is not None
            return build_noctq_workflow(
                models=models,
                prompt=prompt_text,
                negative_prompt=neg_text,
                page_image_name=up_page,
                ref_image_name=None,
                seed=item_seed,
                steps=self.config.steps,
                cfg=self.config.cfg,
                sampler_name=self.config.sampler_name,
                scheduler=self.config.scheduler,
                resolution=res_val,
                lora_strength=self.config.lora_strength,
                cache_device=self.config.cache_device,
                cache_dtype=self.config.cache_dtype,
                use_cache_node=bool(probe["has_qwen21_cache"]),
                filename_prefix=prefix,
            )

        had_existing_output = bool(page.active_output_for(lang, text_mode))
        new_candidates: list[PageCandidate] = []
        page.candidates = []
        page.selected_candidate = None
        self.manifest.save()

        def _on_prog(pinfo: dict[str, Any]) -> None:
            self._emit_status(
                type="comfy_progress",
                stage="candidates",
                index=page_index,
                **pinfo,
            )

        try:
            full_page_uploaded: str | None = None
            panel_uploads: dict[int, str] = {}
            if len(detected_panels) >= 2:
                for dp in detected_panels:
                    panel_uploads[dp.panel_index] = await self.comfy.upload_image(
                        comfy_url,
                        crop_panel(src_path, dp),
                        f"cand_src_{self.manifest.project_id}_{page_index:04d}_p{dp.panel_index}.png",
                    )
            else:
                full_page_uploaded = await self.comfy.upload_image(
                    comfy_url,
                    src_path,
                    f"cand_src_{self.manifest.project_id}_{page_index:04d}.png",
                )

            for k in range(n):
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError("Candidate generation cancelled.")
                cand_seed = base_seed + k * 1009
                t0 = time.monotonic()
                self._emit_status(
                    type="stage",
                    stage="candidates",
                    index=page_index,
                    current=k + 1,
                    total=n,
                    message=f"正在为 {page.filename} 抽候选 {k + 1}/{n}（seed={cand_seed}）...",
                )

                clean_file = cand_dir / f"cand_{k}_clean.png"
                final_file = cand_dir / f"cand_{k}_final_{safe_lang}.png"

                if len(detected_panels) >= 2:
                    rendered_pairs: list[tuple[DetectedPanel, bytes]] = []
                    for p_i, dp in enumerate(detected_panels):
                        if cancel_event and cancel_event.is_set():
                            raise asyncio.CancelledError("Candidate generation cancelled.")
                        p_meta = page.panel_breakdown[p_i] if p_i < len(page.panel_breakdown) else None
                        p_prompt = (p_meta.edit_prompt.strip() if (p_meta and p_meta.edit_prompt.strip()) else page.edit_prompt)
                        p_neg = sanitize_negative_prompt(page.negative_prompt, [p_meta]) if p_meta else sanitize_negative_prompt(page.negative_prompt, [])
                        p_neg = apply_panel_gender_negatives(p_neg, p_meta)
                        bound = compile_panel_prompt(
                            p_prompt,
                            panel=p_meta,
                            memory=self.manifest.book_memory,
                            has_scene_anchor=False,
                            backend=backend_caps,
                            erase_sfx=(text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES),
                            style_id=self.manifest.style_preset,
                        )
                        await self._wait_for_external_gpu_lease(cancel_event)
                        p_bytes, _meta = await self.comfy.execute_workflow(
                            comfy_url,
                            _build_wf_cand(
                                bound,
                                p_neg,
                                panel_uploads[dp.panel_index],
                                cand_seed + p_i,
                                f"manga_remake/cand_{self.manifest.project_id}_{page_index:04d}_{k}_p{dp.panel_index}",
                                int(self.config.resolution),
                            ),
                            on_progress=_on_prog,
                            cancel_event=cancel_event,
                        )
                        rendered_pairs.append((dp, p_bytes))
                    composite_panels_to_page(src_path, rendered_pairs, clean_file)
                else:
                    full_res = (
                        max(self.config.resolution, self.config.full_page_resolution)
                        if page.page_role not in NON_STORY_ROLES
                        else self.config.resolution
                    )
                    full_prompt = compile_panel_prompt(
                        page.edit_prompt,
                        memory=self.manifest.book_memory,
                        has_scene_anchor=False,
                        backend=backend_caps,
                        erase_sfx=(text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES),
                        style_id=self.manifest.style_preset,
                    )
                    clean_neg = sanitize_negative_prompt(page.negative_prompt, page.panel_breakdown)
                    await self._wait_for_external_gpu_lease(cancel_event)
                    img_bytes, _meta = await self.comfy.execute_workflow(
                        comfy_url,
                        _build_wf_cand(
                            full_prompt,
                            clean_neg,
                            full_page_uploaded or "",
                            cand_seed,
                            f"manga_remake/cand_{self.manifest.project_id}_{page_index:04d}_{k}",
                            int(full_res),
                        ),
                        on_progress=_on_prog,
                        cancel_event=cancel_event,
                    )
                    tmp_c = clean_file.with_suffix(".png.tmp")
                    tmp_c.write_bytes(img_bytes)
                    os.replace(tmp_c, clean_file)

                if text_mode == TextMode.CLEAN_TEXTLESS:
                    shutil.copyfile(clean_file, final_file)
                else:
                    self._typeset_base_to_path(page_index, clean_file, final_file, lang)

                cand = PageCandidate(
                    index=k,
                    seed=cand_seed,
                    clean_path=str(clean_file),
                    final_path=str(final_file),
                    elapsed_s=round(time.monotonic() - t0, 2),
                )
                new_candidates.append(cand)
                page.candidates = list(new_candidates)
                if k == 0 and not had_existing_output:
                    self.select_page_candidate(page_index, 0, lock_after=False)
                else:
                    self.manifest.save()

                self._emit_status(
                    type="candidate_update",
                    stage="candidates",
                    index=page_index,
                    current=k + 1,
                    total=n,
                    candidates=[c.model_dump() for c in page.candidates],
                    selected_candidate=page.selected_candidate,
                    message=f"已完成候选 {k + 1}/{n}：{page.filename} (seed={cand_seed}, {cand.elapsed_s}s)",
                )
            return new_candidates
        finally:
            await self.comfy.free_vram(comfy_url)
