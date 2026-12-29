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

from .artifacts import (
    VerificationStamp,
    VerifiedAnchor,
    compute_layout_hash,
    compute_memory_dependency_hash,
    compute_plan_hash,
    evaluate_page_verification,
    is_anchor_valid,
    make_anchor_key,
    sha256_bytes,
    sha256_file,
    snapshot_immutable_anchor,
)
from .comfy_client import ComfyUIClient
from .config import AppConfig
from .director import (
    GateReport,
    _panel_is_closeup,
    compile_panel_prompt,
    compute_panel_input_hash,
    decide_repair_action,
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
from .panels import (
    DetectedPanel,
    OverlayRegion,
    PageLayout,
    composite_panels_to_page,
    crop_panel,
    detect_manga_panels,
    detect_page_layout,
)
from .rendering import RenderReference, build_workflow_from_spec, compile_render_spec
from .router import infer_content_rating, is_cloud_refusal_error, resolve_route
from .styles import TextMode, get_style, migrate_bubble_policy_to_text_mode
from .text_regions import TextComposeResult, compose_page_text, detect_confirmed_bubble_overlays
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
CURRENT_SCHEMA_VERSION = 3

PageStatus = Literal[
    "pending",
    "analyzing",
    "analyzed",
    "blocked",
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


def _invalidate_page_verification(page: PageRecord, *, lang: str | None = None) -> None:
    """Clear hash-bound verification stamp(s) whenever output, plan, or bubbles change."""
    if lang is not None:
        page.final_verification_stamps.pop(lang, None)
        cur_stamp = page.verification_stamp
        if cur_stamp is not None and cur_stamp.language in ("", lang):
            page.verification_status = "unverified"
            page.verified_output_sha256 = ""
            page.verified_plan_revision = ""
            page.verification_stamp = None
        return
    page.verification_status = "unverified"
    page.verified_output_sha256 = ""
    page.verified_plan_revision = ""
    page.verification_stamp = None
    page.final_verification_stamps.clear()
    page.page_audit = None


def find_character_sample_refs(
    manifest: ProjectManifest,
    prof: CharacterProfile,
    max_items: int = 4,
) -> list[dict[str, Any]]:
    """Return ONLY real story appearances for a character (solo panel crops first, zero chapter-wide filler)."""
    tokens = {
        str(t).strip().lower()
        for t in [prof.char_id, prof.canonical_name, *(prof.aliases or [])]
        if str(t).strip()
    }
    char_id_low = prof.char_id.strip().lower()
    ev_snippets = [
        re.sub(r"\s+", "", q)[:12]
        for q in (prof.evidence_quotes or [])
        if q and len(re.sub(r"\s+", "", q)) >= 4
    ]

    solo_refs: list[dict[str, Any]] = []
    multi_refs: list[dict[str, Any]] = []
    page_refs: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, int | None]] = set()

    for pg in manifest.pages:
        if pg.page_role in NON_STORY_ROLES:
            continue
        if prof.chapter_ids and pg.chapter_id and pg.chapter_id not in prof.chapter_ids:
            continue

        matched_panel = False
        pg_layout: list[DetectedPanel] | None = None
        for pm in (pg.panel_breakdown or []):
            actor_ids = {(a.char_id or "").strip().lower() for a in (pm.actors or []) if a.char_id}
            panel_names = {str(c).strip().lower() for c in (pm.characters_in_panel or []) if str(c).strip()}
            hit = (char_id_low in actor_ids) or bool(panel_names & tokens)
            if not hit:
                continue
            matched_panel = True
            if pg_layout is None:
                src_p = Path(pg.source_path)
                if src_p.exists():
                    try:
                        ov = [OverlayRegion.model_validate(x) for x in detect_confirmed_bubble_overlays(src_p)]
                        pg_layout = detect_page_layout(src_p, confirmed_overlays=ov).as_detected_panels()
                    except Exception:
                        pg_layout = []
                else:
                    pg_layout = []
            has_crop = (
                len(pg_layout) >= 2
                and any(d.panel_index == pm.panel_index for d in pg_layout)
            )
            eff_panel_idx = pm.panel_index if has_crop else None
            key = (pg.index, eff_panel_idx)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            is_solo = (len(actor_ids) <= 1 and len(panel_names) <= 1)
            role_lbl = "单人格" if is_solo else "多人格"
            if has_crop:
                ref = {
                    "page_index": pg.index,
                    "panel_index": pm.panel_index,
                    "is_solo": is_solo,
                    "has_panel_crop": True,
                    "label": f"{role_lbl} P{pg.index + 1}·格{pm.panel_index}",
                    "thumb_url": f"/api/project/pages/{pg.index}/panels/{pm.panel_index}/image?layer=source",
                    "full_url": f"/api/project/pages/{pg.index}/panels/{pm.panel_index}/image?layer=source",
                }
            else:
                ref = {
                    "page_index": pg.index,
                    "panel_index": None,
                    "is_solo": is_solo,
                    "has_panel_crop": False,
                    "label": f"{role_lbl}整页 P{pg.index + 1}",
                    "thumb_url": f"/api/images/source/{pg.index}?thumb=1",
                    "full_url": f"/api/images/source/{pg.index}",
                }
            if is_solo:
                solo_refs.append(ref)
            else:
                multi_refs.append(ref)

        if not matched_panel:
            pres_hit = any(str(c).strip().lower() in tokens for c in (pg.characters_present or []))
            dlg_blob = re.sub(r"\s+", "", " ".join(pg.dialogue_read or []))
            ev_hit = bool(dlg_blob and any(sn in dlg_blob for sn in ev_snippets))
            if pres_hit or ev_hit:
                key = (pg.index, None)
                if key not in seen_keys:
                    seen_keys.add(key)
                    page_refs.append(
                        {
                            "page_index": pg.index,
                            "panel_index": None,
                            "is_solo": False,
                            "has_panel_crop": False,
                            "label": f"正文页 P{pg.index + 1}",
                            "thumb_url": f"/api/images/source/{pg.index}?thumb=1",
                            "full_url": f"/api/images/source/{pg.index}",
                        }
                    )

    combined = [*solo_refs, *multi_refs, *page_refs]
    return combined[:max_items]


class PageCandidate(BaseModel):
    """One seed-distinct candidate render kept for comparison, ranking, and full lineage switching."""

    index: int
    seed: int
    clean_path: str = ""
    final_path: str = ""
    panel_artifacts: dict[int, PanelArtifact] = Field(default_factory=dict)
    plan_hash: str = ""
    language: str = ""
    text_mode: str = ""
    elapsed_s: float = 0.0
    label: str = ""
    created_at: float = Field(default_factory=time.time)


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
    proposed_page_role: str = ""
    classification_dispute: str = ""
    chapter_id: str = ""
    scene_id: str = ""
    scene_summary: str = ""
    dialogue_read: list[str] = Field(default_factory=list)
    panel_breakdown: list[PanelDetail] = Field(default_factory=list)
    panel_artifacts: dict[int, PanelArtifact] = Field(default_factory=dict)
    panel_audits: dict[int, PanelAudit] = Field(default_factory=dict)
    layout: PageLayout | None = None
    plan_revision: str = ""
    plan_memory_revision: str = ""
    render_memory_revision: str = ""
    gate_blocked: bool = False
    gate_issues: list[dict[str, Any]] = Field(default_factory=list)
    color_decisions: dict[str, str] = Field(default_factory=dict)
    characters_present: list[str] = Field(default_factory=list)
    bubbles: list[BubbleItem] = Field(default_factory=list)
    bubble_boxes: list[list[float]] = Field(default_factory=list)
    bubbles_user_edited: bool = False
    last_text_compose: TextComposeResult | None = None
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
    verification_status: Literal["unverified", "verified", "failed", "needs_review"] = "unverified"
    verified_output_sha256: str = ""
    verified_plan_revision: str = ""
    verification_stamp: VerificationStamp | None = None
    final_verification_stamps: dict[str, VerificationStamp] = Field(default_factory=dict)
    repair_history: list[dict[str, Any]] = Field(default_factory=list)
    page_audit: PanelAudit | None = None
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
    verified_anchors: dict[str, VerifiedAnchor] = Field(default_factory=dict)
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
        if raw_ver is not None and int(raw_ver) > CURRENT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported future manifest schema_version={raw_ver} "
                f"(supported <= {CURRENT_SCHEMA_VERSION}); refusing to load/overwrite."
            )
        if raw_ver is not None and int(raw_ver) >= CURRENT_SCHEMA_VERSION and not has_legacy_keys:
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
        raw_text = path.read_text(encoding="utf-8")
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Corrupt manifest at {path}; original file preserved untouched: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"Corrupt manifest at {path}: root JSON must be an object.")
        sv = data.get("schema_version", 1)
        try:
            sv_int = int(sv)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Corrupt manifest at {path}: invalid schema_version={sv!r}") from exc
        if sv_int > CURRENT_SCHEMA_VERSION:
            raise RuntimeError(
                f"Manifest at {path} uses newer schema_version={sv_int} (supported <= {CURRENT_SCHEMA_VERSION})."
            )
        return cls.model_validate(data)


def _is_portrait_anchor_candidate(panel_meta: PanelDetail | None) -> bool:
    """Prefer clear front/close-up/mid-shot single-subject regions as character identity anchors."""
    if panel_meta is None:
        return False
    blob = f"{panel_meta.action} {' '.join(panel_meta.characters_and_outfits)} {panel_meta.edit_prompt}".lower()
    if any(bad in blob for bad in ("from behind", "rear view", "back turned", "hands only", "feet only", "silhouette only")):
        return False
    return any(
        good in blob
        for good in ("close-up", "medium shot", "mid-shot", "portrait", "face", "upper body")
    )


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
    """Atomically extract archive into a staging dir and swap so removed files never linger."""
    staging = dest_dir.with_name(f".{dest_dir.name}.staging_{int(time.time() * 1000)}")
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                member_path = Path(info.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    continue
                if member_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                    continue
                target = (staging / member_path).resolve()
                if not str(target).startswith(str(staging.resolve())):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as dst:
                    dst.write(src.read())
        backup = dest_dir.with_name(f".{dest_dir.name}.old_{int(time.time() * 1000)}")
        if dest_dir.exists():
            os.replace(dest_dir, backup)
        os.replace(staging, dest_dir)
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return dest_dir


def open_or_create_project(
    source_path: str | Path,
    output_root: str | Path,
    *,
    defaults: dict[str, Any] | None = None,
) -> ProjectManifest:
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
        except Exception as exc:
            # NEVER silently swallow corrupt/future manifests and overwrite project state!
            raise RuntimeError(
                f"Manifest at {manifest_file} could not be loaded safely (original file preserved): {exc}"
            ) from exc

    pages: list[PageRecord] = []
    for idx, img_path in enumerate(image_paths):
        rel_name = str(img_path.relative_to(scan_dir)).replace("\\", "/")
        prev = existing_by_name.get(rel_name)
        cur_sha = _sha256_file(img_path)
        source_changed = bool(prev and prev.sha256 and prev.sha256 != cur_sha)

        width, height = (0, 0) if (not prev or source_changed) else (prev.width, prev.height)
        if not width or not height:
            try:
                with Image.open(img_path) as im:
                    width, height = im.size
            except Exception:
                width, height = 0, 0

        if prev and not source_changed:
            rec = prev.model_copy(
                update={
                    "index": idx,
                    "source_path": str(img_path),
                    "sha256": cur_sha,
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
            rec.candidates = [
                c
                for c in (rec.candidates or [])
                if (c.clean_path and Path(c.clean_path).exists())
                or (c.final_path and Path(c.final_path).exists())
            ]
            if rec.selected_candidate is not None and not any(
                c.index == rec.selected_candidate for c in rec.candidates
            ):
                rec.selected_candidate = None
            if rec.output_path and not Path(rec.output_path).exists():
                rec.output_path = ""
            if not (rec.output_path or rec.clean_output_path or rec.final_output_path):
                if rec.gate_blocked:
                    rec.status = "blocked"
                else:
                    rec.status = "analyzed" if rec.edit_prompt else "pending"
        else:
            # New page OR same-named source image was replaced on disk -> fresh invalidated record!
            rec = PageRecord(
                index=idx,
                filename=rel_name,
                source_path=str(img_path),
                sha256=cur_sha,
                width=width,
                height=height,
            )
        pages.append(rec)

    if base_manifest:
        # Prune broken/corrupt anchor keys (e.g. legacy "ch1:" / "ch1:w") on load.
        clean_vscene = {
            k: v
            for k, v in (base_manifest.verified_scene_anchors or {}).items()
            if ":" in k and len(k.split(":", 1)[1].strip("_")) >= 2 and v and Path(v).exists()
        }
        clean_vchar = {
            k: v
            for k, v in (base_manifest.verified_character_anchors or {}).items()
            if ":" in k and len(k.split(":", 1)[1].strip("_")) >= 2 and v and Path(v).exists()
        }
        clean_va = {
            k: a
            for k, a in (base_manifest.verified_anchors or {}).items()
            if is_anchor_valid(a)
        }
        manifest = base_manifest.model_copy(
            update={
                "source_dir": str(scan_dir),
                "output_dir": str(project_out),
                "verified_scene_anchors": clean_vscene,
                "verified_character_anchors": clean_vchar,
                "verified_anchors": clean_va,
                "pages": pages,
            }
        )
    else:
        manifest_kwargs: dict[str, Any] = {
            "project_id": project_id,
            "name": display_name,
            "source_dir": str(scan_dir),
            "output_dir": str(project_out),
            "pages": pages,
        }
        if defaults:
            if isinstance(defaults.get("style_preset"), str) and defaults["style_preset"].strip():
                manifest_kwargs["style_preset"] = defaults["style_preset"].strip()
            if isinstance(defaults.get("custom_style"), str):
                manifest_kwargs["custom_style"] = defaults["custom_style"]
            if isinstance(defaults.get("casting_note"), str):
                manifest_kwargs["casting_note"] = defaults["casting_note"]
            if isinstance(defaults.get("target_language"), str) and defaults["target_language"].strip():
                manifest_kwargs["target_language"] = defaults["target_language"].strip()
            if defaults.get("text_mode") is not None:
                try:
                    manifest_kwargs["text_mode"] = TextMode(defaults["text_mode"])
                except ValueError:
                    manifest_kwargs["text_mode"] = TextMode.TRANSLATE_RETYPESET
            if isinstance(defaults.get("use_scene_anchor_ref"), bool):
                manifest_kwargs["use_scene_anchor_ref"] = defaults["use_scene_anchor_ref"]
        manifest = ProjectManifest(**manifest_kwargs)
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
        on_prompt_submitted: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.manifest = manifest
        self.emit = emit or (lambda _evt: None)
        self._on_prompt_submitted = on_prompt_submitted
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

    def _detect_page_layout_with_overlays(
        self,
        src_path: Path,
        page: PageRecord | None = None,
    ) -> PageLayout:
        """Detect panel layout using ONLY strictly confirmed bubble overlays (never unknown boxes)."""
        overlays: list[OverlayRegion] = []
        if src_path.exists():
            try:
                overlays.extend(
                    OverlayRegion.model_validate(item)
                    for item in detect_confirmed_bubble_overlays(src_path)
                )
            except Exception:
                pass
        if page is not None:
            for b in (page.bubbles or []):
                if (
                    getattr(b, "render", True)
                    and getattr(b, "bubble_type", "") != "sfx"
                    and (getattr(b, "source_text", "") or "").strip()
                    and len(getattr(b, "bbox", []) or []) == 4
                ):
                    overlays.append(
                        OverlayRegion(
                            region_id=str(getattr(b, "id", "bubble")),
                            bbox=list(b.bbox),
                            confirmed=True,
                        )
                    )
        return detect_page_layout(src_path, confirmed_overlays=overlays)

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
        max_wait_seconds: float = 300.0,
    ) -> None:
        """Cooperatively wait when local-inference (:30500) reports an active external GPU lease."""
        base_url = (self.config.llm_base_url or "").strip()
        if base_url and ":30500" not in base_url:
            return

        waited_since: float | None = None
        last_notice = 0.0
        deadline = time.monotonic() + max(1.0, float(max_wait_seconds))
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
            if now >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for external GPU lease after {max_wait_seconds:.0f}s "
                    f"(held by {blocker.get('owner') or 'external'})."
                )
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
            await asyncio.sleep(min(poll_interval_s, max(0.1, deadline - now)))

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
        memory.understanding_revision = compute_memory_dependency_hash(memory)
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

        # Automatically resolve conflicting character profiles via VLM Agent on whole-book runs.
        if is_whole_book and any(c.gender_status == "conflict" for c in memory.characters):
            try:
                await self.resolve_cast_conflicts(cancel_event=cancel_event)
                memory = self.manifest.book_memory
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._emit_status(
                    type="warning",
                    stage="resolve_cast",
                    message=f"自动消解角色冲突未完成（可稍后重试）：{exc}",
                )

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

    async def resolve_cast_conflicts(
        self,
        char_ids: list[str] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Use the local VLM agent to inspect real panel crops & dialogue evidence and resolve gender conflicts."""
        bm = self.manifest.book_memory
        locked_ids = {ov.char_id for ov in (bm.character_overrides or []) if ov.locked}
        ch_by_id = {c.chapter_id: c.title for c in (bm.chapters or [])}

        wanted = set(char_ids) if char_ids else None
        targets: list[CharacterProfile] = []
        skipped_locked: list[str] = []
        for prof in (bm.characters or []):
            if wanted is not None and prof.char_id not in wanted:
                continue
            if wanted is None and prof.gender_status != "conflict":
                continue
            if prof.char_id in locked_ids:
                skipped_locked.append(prof.char_id)
                continue
            targets.append(prof)

        resolved: list[str] = []
        remaining: list[str] = []
        details: dict[str, Any] = {}

        for pos, prof in enumerate(targets, start=1):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Cast conflict resolution cancelled.")
            refs = find_character_sample_refs(self.manifest, prof, max_items=3)
            crops: list[tuple[str, bytes]] = []
            for ref in refs:
                pg = self.manifest.pages[ref["page_index"]]
                src = Path(pg.source_path)
                if not src.exists():
                    continue
                if ref.get("panel_index") is not None:
                    try:
                        layout = self._detect_page_layout_with_overlays(src, pg).as_detected_panels()
                        dp = next((d for d in layout if d.panel_index == ref["panel_index"]), None)
                        if dp is not None:
                            crops.append((ref["label"], crop_panel(src, dp)))
                            continue
                    except Exception:
                        pass
                crops.append((ref["label"], src.read_bytes()))

            ch_title = " / ".join(ch_by_id[cid] for cid in (prof.chapter_ids or []) if cid in ch_by_id)
            self._emit_status(
                type="stage",
                stage="resolve_cast",
                current=pos,
                total=len(targets),
                message=f"Agent 自动核验角色 {prof.canonical_name}（{pos}/{len(targets)}，{len(crops)} 张参考图）...",
            )
            await self._wait_for_external_gpu_lease(cancel_event)
            verdict = await self.vlm.resolve_character_conflict(prof, crops, chapter_title=ch_title)

            prof.gender_and_pronouns = verdict["gender_and_pronouns"]
            prof.gender_status = verdict["gender_status"]  # type: ignore[assignment]
            if verdict["life_stage"] != "unknown":
                prof.life_stage = verdict["life_stage"]  # type: ignore[assignment]
            if verdict["appearance"]:
                prof.appearance = verdict["appearance"]
            details[prof.char_id] = verdict
            if prof.gender_status == "confirmed":
                resolved.append(prof.char_id)
            else:
                remaining.append(prof.char_id)

        bm.understanding_revision = compute_memory_dependency_hash(bm)
        bm.updated_at = time.time()
        self.manifest.save()
        return {
            "resolved": resolved,
            "remaining_conflicts": remaining,
            "skipped_locked": skipped_locked,
            "details": details,
        }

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
        """Apply a Gate-approved plan while keeping BookMemory page_role & chapter_id authoritative."""
        page.elapsed_vlm_s = round(elapsed_s, 2)
        bm = self.manifest.book_memory
        note = bm.note_for_page(page.index)
        auth_role = note.page_role if note is not None else page.page_role
        proposed_role = str(getattr(plan, "proposed_page_role", "") or getattr(plan, "page_role", "") or "")
        if auth_role in NON_STORY_ROLES:
            page.page_role = auth_role
            page.page_type = auth_role
            page.chapter_id = ""
            page.scene_id = ""
            if proposed_role and proposed_role != auth_role:
                page.proposed_page_role = proposed_role
                page.classification_dispute = (
                    str(getattr(plan, "classification_dispute", "") or "")
                    or f"planner suggested {proposed_role} for authoritative {auth_role}"
                )
        else:
            page.page_role = auth_role or plan.page_role
            page.page_type = page.page_role
            auth_ch = bm.chapter_for_page(page.index)
            page.chapter_id = auth_ch.chapter_id if auth_ch is not None else plan.chapter_id
            page.scene_id = plan.scene_id
            if proposed_role and proposed_role != page.page_role:
                page.proposed_page_role = proposed_role
                page.classification_dispute = str(getattr(plan, "classification_dispute", "") or "")

        page.dialogue_read = plan.dialogue_read
        page.bubble_boxes = list(getattr(plan, "bubble_boxes", []) or [])
        page.panel_breakdown = plan.panel_breakdown
        page.color_decisions = plan.color_decisions
        page.scene_summary = plan.scene_summary
        page.characters_present = plan.characters_present
        page.edit_prompt = plan.edit_prompt
        page.negative_prompt = plan.negative_prompt
        page.gate_blocked = False
        page.gate_issues = []
        page.plan_memory_revision = bm.understanding_revision
        page.plan_revision = compute_plan_hash(page)
        _invalidate_page_verification(page)
        page.status = (
            "done"
            if page.active_output_for(
                self.manifest.target_language, self.manifest.text_mode
            )
            else "analyzed"
        )

    def _draft_and_validate_plan(
        self,
        page: PageRecord,
        plan: Any,
        layout: list[DetectedPanel],
    ) -> tuple[PageRecord, GateReport]:
        """Apply candidate plan onto an isolated draft copy and run the deterministic Pre-Render Gate."""
        draft = page.model_copy(deep=True)
        self._apply_page_plan(draft, plan, 0.0)
        gate = validate_director_plan(
            self.manifest.book_memory,
            draft,
            layout,
            backend=infer_backend_capabilities(self.config),
        )
        return draft, gate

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
        batch_size: int = 1,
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
            is_blocked = bool(page.gate_blocked or page.status == "blocked")
            if page.edit_prompt and not force and not stale_plan and not is_blocked:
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
        casting_guidance = (
            f"Project casting note: {self.manifest.casting_note.strip()}"
            if (self.manifest.casting_note or "").strip()
            else ""
        )

        def _gate_constraint_text(ctx_slice: Any, gate: GateReport) -> str:
            detail = "; ".join(
                f"P{iss.panel_index or '-'}:{iss.code} expected={iss.expected} actual={iss.actual}"
                for iss in gate.blocking_issues()
            )
            allowed_chars = [c.char_id for c in (ctx_slice.characters or [])]
            allowed_scenes = [s.scene_id for s in (ctx_slice.scenes or [])]
            if ctx_slice.page_role in NON_STORY_ROLES:
                role_hint = (
                    f"This page has authoritative non-story role='{ctx_slice.page_role}'. "
                    "Set chapter_id='', scene_id='', and do NOT bind story char_id values in actors[]."
                )
            else:
                role_hint = (
                    f"Allowed scene_id values: {allowed_scenes}. "
                    f"Allowed char_id values: {allowed_chars} (use char_id=null, resolution='unknown' for anyone else)."
                )
            return f"PREVIOUS PLAN FAILED PRE-RENDER GATE ({detail}). {role_hint}"

        async def _plan_single_page(idx: int, *, _heal_guidance: str = "", _healed: bool = False) -> None:
            pos = pos_map[idx]
            page = self.manifest.pages[idx]
            # Keep previous valid plan intact until the draft passes Gate!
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
                cur_sha = _sha256_file(src_path)
                page.sha256 = cur_sha
                note = self.manifest.book_memory.note_for_page(idx)
                auth_role = note.page_role if note is not None else page.page_role
                page.page_role = auth_role
                page.page_type = auth_role
                ctx_slice = self.manifest.book_memory.build_context_slice(
                    idx,
                    self.manifest.pages,
                    window=self.config.context_window,
                )
                detected_panels = (
                    self._detect_page_layout_with_overlays(src_path, page).as_detected_panels()
                    if (self.config.panel_by_panel and auth_role not in NON_STORY_ROLES)
                    else []
                )
                merged_guidance = "\n".join(
                    g for g in (casting_guidance, extra_guidance.strip(), _heal_guidance.strip()) if g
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

                # ALWAYS validate draft BEFORE publishing — on BOTH first attempt AND retry!
                _draft, gate = self._draft_and_validate_plan(page, plan, detected_panels)
                if not gate.passed:
                    if not _healed:
                        self._emit_status(
                            type="warning",
                            stage="analyze",
                            index=idx,
                            message=f"门禁检测到 {page.filename} 问题，自动自愈重规划：{gate.summary_text()}",
                        )
                        await _plan_single_page(
                            idx,
                            _heal_guidance=_gate_constraint_text(ctx_slice, gate),
                            _healed=True,
                        )
                        return
                    # Second Gate failure: BLOCK page, NEVER publish invalid draft as analyzed!
                    page.status = "blocked"
                    page.gate_blocked = True
                    page.gate_issues = [i.model_dump() for i in gate.blocking_issues()]
                    page.error = gate.summary_text()
                    self.manifest.save()
                    self._emit_status(
                        type="page_update",
                        stage="gate",
                        index=idx,
                        status="blocked",
                        current=pos,
                        total=len(indices),
                        error=page.error,
                        gate=gate.model_dump(),
                        message=f"门禁拦截（草稿未发布）{page.filename}: {page.error}",
                    )
                    return

                self._apply_page_plan(page, plan, time.monotonic() - t0)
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
                self._detect_page_layout_with_overlays(src_path, pg).as_detected_panels()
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
                _draft, gate = self._draft_and_validate_plan(page, plan, [])
                if not gate.passed:
                    ctx_s = self.manifest.book_memory.build_context_slice(
                        idx, self.manifest.pages, window=self.config.context_window
                    )
                    self._emit_status(
                        type="warning",
                        stage="analyze",
                        index=idx,
                        message=f"批量规划 {page.filename} 触发门禁，自动单页自愈：{gate.summary_text()}",
                    )
                    await _plan_single_page(
                        idx,
                        _heal_guidance=_gate_constraint_text(ctx_s, gate),
                        _healed=True,
                    )
                    continue
                self._apply_page_plan(page, plan, per_page_elapsed)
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
        """Pure CPU instant re-typesetting using unified text_regions.compose_page_text()."""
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
        self._typeset_base_to_path(page_index, base_path, out_file, lang)
        page.elapsed_typeset_s = round(time.monotonic() - t0, 3)
        page.final_outputs[lang] = str(out_file)
        if lang == self.manifest.target_language:
            page.final_output_path = str(out_file)
            page.output_path = str(out_file)
        elif not page.output_path:
            page.output_path = str(out_file)
        # Invalidate ONLY the affected final language variant (never clobber unrelated language stamps).
        _invalidate_page_verification(page, lang=lang)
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

        # Fast-path: if every unlocked page already has a clean base and we're not forcing GPU rerender,
        # re-typeset on CPU without even probing ComfyUI!
        if text_mode == TextMode.TRANSLATE_RETYPESET and not force:
            needs_gpu = [
                i
                for i in indices
                if not self.manifest.pages[i].locked
                and not (
                    self.manifest.pages[i].clean_output_path
                    and Path(self.manifest.pages[i].clean_output_path).exists()
                )
            ]
            if not needs_gpu:
                for pos, idx in enumerate(indices, start=1):
                    pg_cur = self.manifest.pages[idx]
                    if pg_cur.locked:
                        self._emit_status(
                            type="page_skipped",
                            stage="typeset",
                            index=idx,
                            current=pos,
                            total=len(indices),
                            message=f"跳过已锁定页面 {pg_cur.filename} 🔒",
                        )
                        continue
                    out_file = self.retypeset_page(idx, target_language=lang)
                    self._emit_status(
                        type="page_update",
                        stage="typeset",
                        index=idx,
                        status="done",
                        current=pos,
                        total=len(indices),
                        output_ready=True,
                        elapsed_typeset_s=pg_cur.elapsed_typeset_s,
                        message=f"无 GPU 即时重排：{pg_cur.filename} -> {out_file.parent.name} ({pg_cur.elapsed_typeset_s}s)",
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

        # Phase 1 -> Phase 2 boundary: REQUIRE confirmed LLM VRAM release before handing GPU to ComfyUI.
        self._emit_status(
            type="stage",
            stage="vram_handoff",
            current=0,
            total=len(indices),
            message="释放 LLM 显存 -> 移交 ComfyUI 批量渲染...",
        )
        unloaded = await self.vlm.unload_vram()
        if not unloaded:
            raise RuntimeError(
                "VLM VRAM unload could not be confirmed; blocking ComfyUI submission to protect single-GPU memory."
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

                    detected_panels: list[DetectedPanel] = []
                    if (
                        self.config.panel_by_panel
                        and page.page_role not in NON_STORY_ROLES
                        and text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES
                    ):
                        detected_panels = self._detect_page_layout_with_overlays(src_path, page).as_detected_panels()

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
                        layout_hash = compute_layout_hash(detected_panels)
                        plan_hash = compute_plan_hash(page)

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
                        panel_anchor_shas: dict[str, str] = {}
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

                            scene_ref_up: str | None = None
                            char_ref_up: str | None = None
                            refs_meta: list[RenderReference] = []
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
                                        refs_meta.append(
                                            RenderReference(
                                                role="scene",
                                                key=f"page:{idx}:scene:{scene_key}",
                                                path="",
                                                sha256=panel_anchor_shas.get(scene_key, ""),
                                            )
                                        )
                                    elif (
                                        global_scene_key
                                        and is_scene_anchor_compatible(
                                            None,
                                            list(dp.bbox),
                                            None,
                                            p_meta,
                                            self.manifest.scene_anchor_actors.get(global_scene_key, []),
                                            cur_actor_ids,
                                        )
                                    ):
                                        s_va_key = make_anchor_key(ch_prefix, scene_key)
                                        s_va = self.manifest.verified_anchors.get(s_va_key)
                                        s_local = ""
                                        s_sha = ""
                                        if s_va is not None and is_anchor_valid(s_va):
                                            s_local = s_va.snapshot_path
                                            s_sha = s_va.image_sha256
                                        elif global_scene_key in self.manifest.verified_scene_anchors:
                                            cand_p = self.manifest.verified_scene_anchors[global_scene_key]
                                            if Path(cand_p).exists():
                                                s_local = cand_p
                                                s_sha = sha256_file(Path(cand_p))
                                        if s_local:
                                            s_slug = re.sub(r"[^\w]+", "_", global_scene_key).strip("_")
                                            scene_ref_up = await _upload_cached(
                                                s_local,
                                                f"sanchor_{self.manifest.project_id}_{s_slug}.png",
                                            )
                                            if scene_ref_up:
                                                refs_meta.append(
                                                    RenderReference(
                                                        role="scene",
                                                        key=global_scene_key,
                                                        path=s_local,
                                                        sha256=s_sha,
                                                    )
                                                )
                                if panel_char_key:
                                    c_va = self.manifest.verified_anchors.get(panel_char_key)
                                    c_local = ""
                                    c_sha = ""
                                    if c_va is not None and is_anchor_valid(c_va):
                                        c_local = c_va.snapshot_path
                                        c_sha = c_va.image_sha256
                                    elif panel_char_key in self.manifest.verified_character_anchors:
                                        cand_c = self.manifest.verified_character_anchors[panel_char_key]
                                        if Path(cand_c).exists():
                                            c_local = cand_c
                                            c_sha = sha256_file(Path(cand_c))
                                    if c_local:
                                        c_slug = re.sub(r"[^\w]+", "_", panel_char_key).strip("_")
                                        char_ref_up = await _upload_cached(
                                            c_local,
                                            f"canchor_{self.manifest.project_id}_{c_slug}.png",
                                        )
                                        if char_ref_up:
                                            refs_meta.append(
                                                RenderReference(
                                                    role="char",
                                                    key=panel_char_key,
                                                    path=c_local,
                                                    sha256=c_sha,
                                                )
                                            )
                            elif uploaded_ref_name and self.manifest.reference_image_path and Path(self.manifest.reference_image_path).exists():
                                refs_meta.append(
                                    RenderReference(
                                        role="style",
                                        key="project_ref",
                                        path=self.manifest.reference_image_path,
                                        sha256=sha256_file(Path(self.manifest.reference_image_path)),
                                    )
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
                            spec = compile_render_spec(
                                source_hash=src_sha,
                                region_id=f"p{dp.panel_index:02d}",
                                layout_hash=layout_hash,
                                plan_hash=plan_hash,
                                prompt=bound_prompt,
                                negative_prompt=p_neg,
                                config=self.config,
                                models=models,
                                resolution=self.config.resolution,
                                seed=seed + p_i,
                                references=refs_meta,
                                use_cache_node=bool(probe["has_qwen21_cache"]),
                                filename_prefix=f"manga_remake/{self.manifest.project_id}_{idx:04d}_p{dp.panel_index}",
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
                                build_workflow_from_spec(
                                    spec,
                                    page_image_name=up_panel,
                                    ref_image_name=active_ref,
                                    extra_ref_image_names=extra_refs or None,
                                ),
                                on_progress=_on_prog,
                                cancel_event=cancel_event,
                                on_prompt_submitted=self._on_prompt_submitted,
                            )
                            rendered_pairs.append((dp, p_bytes))

                            # Persist individual panel PNG + PanelArtifact for zero-waste single-panel repair.
                            p_file = page_panel_dir / f"p{dp.panel_index:02d}.png"
                            p_tmp = p_file.with_suffix(".png.tmp")
                            p_tmp.write_bytes(p_bytes)
                            os.replace(p_tmp, p_file)
                            p_sha = sha256_bytes(p_bytes)
                            page.panel_artifacts[dp.panel_index] = PanelArtifact(
                                panel_index=dp.panel_index,
                                image_path=str(p_file),
                                image_sha256=p_sha,
                                input_hash=spec.input_hash,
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
                                panel_anchor_shas[scene_key] = p_sha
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
                        # Enforce Pre-Render Gate on FULL-PAGE renders too (non-story & unsplit story)!
                        full_gate = validate_director_plan(
                            self.manifest.book_memory,
                            page,
                            detected_panels,
                            backend=backend_caps,
                        )
                        if not full_gate.passed:
                            page.status = "blocked"
                            page.gate_blocked = True
                            page.gate_issues = [i.model_dump() for i in full_gate.blocking_issues()]
                            page.error = full_gate.summary_text()
                            self.manifest.save()
                            self._emit_status(
                                type="page_update",
                                stage="gate",
                                index=idx,
                                status="blocked",
                                current=pos,
                                total=len(indices),
                                error=page.error,
                                gate=full_gate.model_dump(),
                                message=f"导演门禁拦截（整页）{page.filename}: {page.error}",
                            )
                            continue

                        uploaded_page = await self.comfy.upload_image(
                            comfy_url, src_path, f"page_{self.manifest.project_id}_{idx:04d}.png"
                        )
                        active_ref = uploaded_ref_name
                        full_res = (
                            max(self.config.resolution, self.config.full_page_resolution)
                            if page.page_role not in NON_STORY_ROLES
                            else self.config.resolution
                        )
                        full_prompt = compile_panel_prompt(
                            page.edit_prompt,
                            panels=page.panel_breakdown,
                            memory=self.manifest.book_memory,
                            has_scene_anchor=False,
                            backend=backend_caps,
                            erase_sfx=(text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES),
                            style_id=self.manifest.style_preset,
                        )
                        full_neg = sanitize_negative_prompt(page.negative_prompt, page.panel_breakdown)
                        refs_meta = (
                            [
                                RenderReference(
                                    role="style",
                                    key="project_ref",
                                    path=self.manifest.reference_image_path,
                                    sha256=sha256_file(Path(self.manifest.reference_image_path)),
                                )
                            ]
                            if (active_ref and self.manifest.reference_image_path and Path(self.manifest.reference_image_path).exists())
                            else []
                        )
                        spec = compile_render_spec(
                            source_hash=page.sha256 or sha256_file(src_path),
                            region_id="full_page",
                            layout_hash=compute_layout_hash(detected_panels),
                            plan_hash=compute_plan_hash(page),
                            prompt=full_prompt,
                            negative_prompt=full_neg,
                            config=self.config,
                            models=models,
                            resolution=full_res,
                            seed=seed,
                            references=refs_meta,
                            use_cache_node=bool(probe["has_qwen21_cache"]),
                            filename_prefix=f"manga_remake/{self.manifest.project_id}_{idx:04d}",
                        )
                        await self._wait_for_external_gpu_lease(cancel_event)
                        img_bytes, _meta = await self.comfy.execute_workflow(
                            comfy_url,
                            build_workflow_from_spec(
                                spec,
                                page_image_name=uploaded_page,
                                ref_image_name=active_ref,
                            ),
                            on_progress=_on_prog,
                            cancel_event=cancel_event,
                            on_prompt_submitted=self._on_prompt_submitted,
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

                    _invalidate_page_verification(page)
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

        # Invalidate anchors, memory revision, and dependent page verifications when identity/gender/age changes.
        self.manifest.book_memory.understanding_revision = compute_memory_dependency_hash(
            self.manifest.book_memory
        )
        if set(clean_fields) & {"gender_and_pronouns", "gender_status", "life_stage", "appearance"}:
            suffix = f":{re.sub(r'[^\w\-]+', '_', char_id.lower()).strip('_')}"
            for store in (
                self.manifest.character_anchors,
                self.manifest.verified_character_anchors,
                self.manifest.verified_anchors,
            ):
                for k in list(store):
                    if k.endswith(suffix):
                        store.pop(k, None)
            for pg in self.manifest.pages:
                if any(
                    a.char_id == char_id
                    for pm in pg.panel_breakdown
                    for a in pm.actors
                ):
                    pg.plan_revision = compute_plan_hash(pg) + f"_ov{int(time.time() * 1000)}"
                    _invalidate_page_verification(pg)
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
        page.plan_revision = compute_plan_hash(page)
        _invalidate_page_verification(page)
        self.manifest.save()
        return new_detail

    def validate_page_plan(self, page_index: int) -> GateReport:
        """Run the deterministic Pre-Render Director Gate for one page."""
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        layout = (
            self._detect_page_layout_with_overlays(Path(page.source_path), page).as_detected_panels()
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
        cancel_event: asyncio.Event | None = None,
    ) -> list[PanelAudit]:
        """Run root-cause VLM visual audit and issue hash-bound VerificationStamp ONLY when all checks pass."""
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        src_path = Path(page.source_path)
        audits: list[PanelAudit] = []
        ch_prefix = page.chapter_id or "default"
        lang = self.manifest.target_language
        text_mode = self.manifest.text_mode
        style_obj = get_style(self.manifest.style_preset)
        src_sha = sha256_file(src_path) if src_path.exists() else ""
        mem_hash = compute_memory_dependency_hash(self.manifest.book_memory, page.chapter_id)
        plan_hash = compute_plan_hash(page)
        layout: list[DetectedPanel] = []
        reviewed_layer: Literal["panel", "clean", "final", "composite"] = "final"
        reviewed_sha = ""
        covered_ids: list[int] = []
        artifact_hashes: dict[int, str] = {}
        all_expected_ok = False
        any_failed = False

        if page.panel_artifacts:
            layout = self._detect_page_layout_with_overlays(src_path, page).as_detected_panels()
            layout_by_idx = {dp.panel_index: dp for dp in layout}
            expected_ids = sorted(layout_by_idx.keys()) if layout else sorted(page.panel_artifacts.keys())
            wanted = sorted(set(int(x) for x in panel_indices)) if panel_indices else sorted(page.panel_artifacts.keys())
            reviewed_layer = "panel"

            for p_idx in wanted:
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError("Audit cancelled.")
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
                reviewed_sha = sha256_bytes(ren_bytes)
                await self._wait_for_external_gpu_lease(cancel_event=cancel_event)
                audit = await self.vlm.critique_panel(
                    source_crop=src_crop,
                    rendered_crop=ren_bytes,
                    expected_facts=expected_facts,
                    panel_index=p_idx,
                    style_id=style_obj.id,
                    style_directive=style_obj.style_directive,
                )
                page.panel_audits[p_idx] = audit
                art.image_sha256 = reviewed_sha
                art.audit_status = (
                    "passed"
                    if audit.verdict == "pass"
                    else ("failed" if audit.verdict == "fail" else "needs_review")
                )
                # Promote ONLY audited-PASS panels into IMMUTABLE content-addressed anchors!
                if audit.verdict == "pass" and page.page_role not in NON_STORY_ROLES and p_meta is not None:
                    c_key = resolve_panel_character_anchor_key(ch_prefix, p_meta, self.manifest.book_memory)
                    if c_key and _is_portrait_anchor_candidate(p_meta):
                        snap_p, snap_sha = snapshot_immutable_anchor(Path(self.manifest.output_dir), Path(art.image_path))
                        self.manifest.verified_character_anchors[c_key] = str(snap_p)
                        self.manifest.verified_anchors[c_key] = VerifiedAnchor(
                            key=c_key,
                            kind="character",
                            snapshot_path=str(snap_p),
                            image_sha256=snap_sha,
                            source_page_index=page_index,
                            source_panel_index=p_idx,
                            actor_ids=[a.char_id for a in p_meta.actors if a.char_id],
                            memory_dependency_hash=mem_hash,
                            plan_hash=plan_hash,
                        )
                    s_id = (p_meta.scene_id or p_meta.scene_group or "").strip().lower()
                    if s_id:
                        gs_key = make_anchor_key(ch_prefix, s_id)
                        if gs_key and gs_key not in self.manifest.verified_scene_anchors:
                            snap_p, snap_sha = snapshot_immutable_anchor(Path(self.manifest.output_dir), Path(art.image_path))
                            self.manifest.verified_scene_anchors[gs_key] = str(snap_p)
                            self.manifest.scene_anchor_actors[gs_key] = [
                                a.char_id for a in p_meta.actors if a.char_id
                            ]
                            self.manifest.verified_anchors[gs_key] = VerifiedAnchor(
                                key=gs_key,
                                kind="scene",
                                snapshot_path=str(snap_p),
                                image_sha256=snap_sha,
                                source_page_index=page_index,
                                source_panel_index=p_idx,
                                actor_ids=[a.char_id for a in p_meta.actors if a.char_id],
                                memory_dependency_hash=mem_hash,
                                plan_hash=plan_hash,
                            )
                audits.append(audit)

            # Evaluate WHOLE-PAGE coverage against ALL expected panels (NEVER just the audited subset!).
            for e_idx in expected_ids:
                e_art = page.panel_artifacts.get(e_idx)
                e_aud = page.panel_audits.get(e_idx)
                if e_art is not None and e_art.image_path and Path(e_art.image_path).exists():
                    e_sha = sha256_file(Path(e_art.image_path))
                    artifact_hashes[e_idx] = e_sha
                    if e_aud is not None:
                        covered_ids.append(e_idx)
                        if e_aud.verdict == "fail":
                            any_failed = True
            all_expected_ok = (
                bool(expected_ids)
                and set(covered_ids) == set(expected_ids)
                and all(
                    page.panel_audits.get(e_idx) is not None
                    and page.panel_audits[e_idx].verdict == "pass"
                    for e_idx in expected_ids
                )
            )
            if any(page.panel_audits.get(e_idx) is not None and page.panel_audits[e_idx].verdict == "fail" for e_idx in expected_ids):
                any_failed = True
        else:
            # Full-page QA path: audit the actual ACTIVE output layer when available so
            # reviewed bytes match the signed artifact (never silently reviewing clean while signing final!).
            active_out_str = page.active_output_for(lang, text_mode)
            clean_str = page.clean_output_path
            if text_mode == TextMode.CLEAN_TEXTLESS:
                ren_path_str = clean_str or active_out_str
                reviewed_layer = "clean"
            elif active_out_str and Path(active_out_str).exists():
                ren_path_str = active_out_str
                reviewed_layer = "final"
            else:
                ren_path_str = clean_str
                reviewed_layer = "clean"

            if ren_path_str and Path(ren_path_str).exists() and src_path.exists():
                expected_facts = {
                    "scene_id": page.scene_id,
                    "scene_summary": page.scene_summary,
                    "characters_present": list(page.characters_present),
                    "panels": [
                        {
                            "panel_index": p.panel_index,
                            "location": p.location,
                            "indoor_or_outdoor": p.indoor_or_outdoor,
                            "lighting": p.lighting,
                            "characters_and_outfits": list(p.characters_and_outfits)[:4],
                            "subject_gender": p.subject_gender,
                            "action": p.action,
                        }
                        for p in (page.panel_breakdown or [])[:8]
                    ],
                }
                ren_bytes = Path(ren_path_str).read_bytes()
                reviewed_sha = sha256_bytes(ren_bytes)
                await self._wait_for_external_gpu_lease(cancel_event=cancel_event)
                audit = await self.vlm.critique_panel(
                    source_crop=src_path.read_bytes(),
                    rendered_crop=ren_bytes,
                    expected_facts=expected_facts,
                    panel_index=0,
                    style_id=style_obj.id,
                    style_directive=style_obj.style_directive,
                )
                page.page_audit = audit
                audits.append(audit)
                covered_ids = [0]
                all_expected_ok = audit.verdict == "pass"
                any_failed = audit.verdict == "fail"

        # Hash-bound page-level verification stamp (strictly distinct from `done`).
        active_out = page.active_output_for(lang, text_mode)
        active_sha = sha256_file(Path(active_out)) if (active_out and Path(active_out).exists()) else ""
        clean_sha = (
            sha256_file(Path(page.clean_output_path))
            if (page.clean_output_path and Path(page.clean_output_path).exists())
            else ""
        )
        text_complete = True
        if text_mode != TextMode.CLEAN_TEXTLESS and page.last_text_compose is not None:
            text_complete = bool(page.last_text_compose.complete)

        if not audits:
            _invalidate_page_verification(page)
        elif any_failed:
            page.verification_status = "failed"
            page.verified_output_sha256 = ""
            page.verified_plan_revision = ""
            page.verification_stamp = None
            page.final_verification_stamps.pop(lang, None)
        elif all_expected_ok and active_sha and (text_mode == TextMode.CLEAN_TEXTLESS or text_complete):
            stamp = VerificationStamp(
                source_sha256=src_sha,
                layout_hash=compute_layout_hash(layout),
                plan_hash=plan_hash,
                memory_dependency_hash=mem_hash,
                artifact_hashes=artifact_hashes,
                clean_sha256=clean_sha,
                final_sha256=active_sha if text_mode != TextMode.CLEAN_TEXTLESS else clean_sha,
                reviewed_layer=reviewed_layer,
                reviewed_sha256=reviewed_sha,
                language=lang,
                text_mode=text_mode.value,
                covered_region_ids=sorted(set(covered_ids)),
                text_complete=text_complete,
            )
            page.verification_status = "verified"
            page.verified_output_sha256 = active_sha
            page.verified_plan_revision = page.plan_revision or plan_hash
            page.verification_stamp = stamp
            if text_mode != TextMode.CLEAN_TEXTLESS:
                page.final_verification_stamps[lang] = stamp
        else:
            page.verification_status = "needs_review"
            page.verified_output_sha256 = ""
            page.verified_plan_revision = ""
            page.verification_stamp = None
            page.final_verification_stamps.pop(lang, None)

        self.manifest.save()
        return audits

    async def repair_panels(
        self,
        page_index: int,
        panel_indices: list[int],
        cancel_event: asyncio.Event | None = None,
        *,
        manage_vram: bool = True,
        comfy_url_override: str = "",
        models_override: Any = None,
        has_cache_node: bool = False,
    ) -> Path:
        """Re-render ONLY the specified panel_indices using unified RenderSpec and re-composite on CPU."""
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        if page.locked:
            raise ValueError("当前页面已锁定，请先解锁再修复。")
        if self.manifest.text_mode == TextMode.PRESERVE_ORIGINAL_BUBBLES:
            raise ValueError("Single-panel repair is not supported in preserve_original_bubbles mode.")

        src_path = Path(page.source_path)
        detected_panels = self._detect_page_layout_with_overlays(src_path, page).as_detected_panels()
        if len(detected_panels) < 2:
            raise ValueError("Page does not have multiple panels for single-panel repair.")

        backend_caps = infer_backend_capabilities(self.config)
        gate = validate_director_plan(self.manifest.book_memory, page, detected_panels, backend=backend_caps)
        if not gate.passed:
            raise ValueError(f"Pre-render gate blocked repair: {gate.summary_text()}")

        target_set = set(int(i) for i in panel_indices)
        for dp in detected_panels:
            if dp.panel_index in target_set:
                continue
            art = page.panel_artifacts.get(dp.panel_index)
            if art is None or not art.image_path or not Path(art.image_path).exists():
                raise FileNotFoundError(
                    f"Cannot run single-panel repair: untouched panel {dp.panel_index} artifact missing."
                )

        if comfy_url_override:
            comfy_url = comfy_url_override
            models = models_override
            use_cache_flag = has_cache_node
        else:
            probe = await self.comfy.probe()
            if not probe["ok"]:
                raise RuntimeError(f"ComfyUI unreachable: {probe['error']}")
            comfy_url = probe["url"]
            models = (
                auto_select_models(probe["object_info"], self.config)
                if self.config.workflow_preset != "custom"
                else None
            )
            use_cache_flag = bool(probe.get("has_qwen21_cache"))

        if manage_vram:
            unloaded = await self.vlm.unload_vram()
            if not unloaded:
                raise RuntimeError(
                    "VLM VRAM unload could not be confirmed; blocking panel repair submission."
                )

        page_panel_dir = Path(self.manifest.output_dir) / "panels" / f"{page_index:04d}_{Path(page.filename).stem}"
        page_panel_dir.mkdir(parents=True, exist_ok=True)
        ch_prefix = page.chapter_id or "default"
        src_sha = page.sha256 or _sha256_file(src_path)
        layout_hash = compute_layout_hash(detected_panels)
        plan_hash = compute_plan_hash(page)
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
                refs_meta: list[RenderReference] = []
                if (
                    self.manifest.use_scene_anchor_ref
                    and panel_char_key
                    and panel_char_key in self.manifest.verified_character_anchors
                ):
                    c_path = Path(self.manifest.verified_character_anchors[panel_char_key])
                    va = self.manifest.verified_anchors.get(panel_char_key)
                    if c_path.exists() and (va is None or is_anchor_valid(va)):
                        active_ref = await self.comfy.upload_image(
                            comfy_url, c_path, f"rchar_{self.manifest.project_id}_{dp.panel_index}.png"
                        )
                        refs_meta.append(
                            RenderReference(
                                role="char",
                                key=panel_char_key,
                                path=str(c_path),
                                sha256=va.image_sha256 if va else sha256_file(c_path),
                            )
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

                spec = compile_render_spec(
                    source_hash=src_sha,
                    region_id=f"p{dp.panel_index:02d}",
                    layout_hash=layout_hash,
                    plan_hash=plan_hash,
                    prompt=bound_prompt,
                    negative_prompt=p_neg,
                    config=self.config,
                    models=models,
                    resolution=self.config.resolution,
                    seed=item_seed,
                    references=refs_meta,
                    use_cache_node=use_cache_flag,
                    filename_prefix=prefix,
                )
                wf = build_workflow_from_spec(
                    spec,
                    page_image_name=up_panel,
                    ref_image_name=active_ref,
                )

                await self._wait_for_external_gpu_lease(cancel_event)
                p_bytes, _meta = await self.comfy.execute_workflow(
                    comfy_url,
                    wf,
                    cancel_event=cancel_event,
                    on_prompt_submitted=self._on_prompt_submitted,
                )
                p_file = page_panel_dir / f"p{dp.panel_index:02d}.png"
                p_tmp = p_file.with_suffix(".png.tmp")
                p_tmp.write_bytes(p_bytes)
                os.replace(p_tmp, p_file)
                page.panel_artifacts[dp.panel_index] = PanelArtifact(
                    panel_index=dp.panel_index,
                    image_path=str(p_file),
                    image_sha256=sha256_bytes(p_bytes),
                    input_hash=spec.input_hash,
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
            _invalidate_page_verification(page)
            page.status = "done"
            self.manifest.save()
            return out_path
        finally:
            if manage_vram:
                await self.comfy.free_vram(comfy_url)

    async def verify_and_heal_pages(
        self,
        page_indices: list[int],
        *,
        max_reroll_candidates: int = 3,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Closed-loop 3-phase QA using single authoritative ``decide_repair_action()`` router."""
        locked_char_ids = {
            ov.char_id
            for ov in (self.manifest.book_memory.character_overrides or [])
            if ov.locked
        }
        style_obj = get_style(self.manifest.style_preset)
        lang = self.manifest.target_language

        verified: list[int] = []
        healed: list[int] = []
        failed: list[int] = []
        needs_review: list[int] = []
        skipped_locked: list[int] = []
        details: dict[str, Any] = {}

        panel_repairs: list[tuple[int, list[int]]] = []
        full_rerolls: list[int] = []
        replanned_renders: list[int] = []

        def _already_attempted(page: PageRecord, input_hash: str, action: str) -> bool:
            return any(
                h.get("input_hash") == input_hash and h.get("action") == action
                for h in (page.repair_history or [])
            )

        def _record_attempt(page: PageRecord, input_hash: str, action: str, origin: str) -> None:
            page.repair_history.append(
                {
                    "input_hash": input_hash,
                    "action": action,
                    "origin": origin,
                    "ts": time.time(),
                }
            )

        # Phase A: Batch VLM audit & root-cause routing (VLM stays hot!).
        valid_indices = [i for i in page_indices if 0 <= i < len(self.manifest.pages)]
        for pos, idx in enumerate(valid_indices, start=1):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("QA verification cancelled.")
            page = self.manifest.pages[idx]
            if page.locked:
                skipped_locked.append(idx)
                details[str(idx)] = {"status": "skipped_locked", "reason": "页面已锁定"}
                continue
            active_out = page.active_output_for(lang, self.manifest.text_mode)
            if not active_out:
                details[str(idx)] = {"status": "skipped_unrendered", "reason": "尚未出图"}
                continue

            self._emit_status(
                type="stage",
                stage="qa_audit",
                index=idx,
                current=pos,
                total=len(valid_indices),
                message=f"VLM 视觉审片 {page.filename}（{pos}/{len(valid_indices)}）...",
            )
            audits = await self.audit_page_panels(idx, cancel_event=cancel_event)
            if page.verification_status == "verified":
                verified.append(idx)
                details[str(idx)] = {
                    "status": "verified",
                    "audits": [a.model_dump() for a in audits],
                }
                continue

            fail_audits = [a for a in audits if a.verdict == "fail"]
            has_locked_ov = False
            for fa in fail_audits:
                pm = next((p for p in page.panel_breakdown if p.panel_index == fa.panel_index), None)
                if pm and any(a.char_id in locked_char_ids for a in pm.actors if a.char_id):
                    has_locked_ov = True

            action = decide_repair_action(
                audits,
                split_mode=(len(page.panel_artifacts) >= 2),
                has_locked_override=has_locked_ov,
            )
            cur_hash = compute_plan_hash(page)

            if action == "cpu_retypeset":
                if not _already_attempted(page, cur_hash, action):
                    _record_attempt(page, cur_hash, action, "typeset")
                    self.retypeset_page(idx, target_language=lang)
                    re_audits = await self.audit_page_panels(idx, cancel_event=cancel_event)
                    if page.verification_status == "verified":
                        healed.append(idx)
                        verified.append(idx)
                        details[str(idx)] = {"status": "healed_cpu_retypeset", "audits": [a.model_dump() for a in re_audits]}
                        continue
                page.verification_status = "needs_review"
                needs_review.append(idx)
                details[str(idx)] = {"status": "needs_review", "action": action, "reason": "CPU 重排后仍未通过验收"}
            elif action == "replan_and_rerender":
                if not _already_attempted(page, cur_hash, action):
                    _record_attempt(page, cur_hash, action, "plan")
                    feedback_lines = [
                        f"P{a.panel_index} {d.code}: source='{d.source_fact}' planned='{d.planned_fact}' rendered='{d.rendered_fact}' ({d.observation})"
                        for a in fail_audits
                        for d in a.defects
                    ]
                    self._emit_status(
                        type="stage",
                        stage="qa_replan",
                        index=idx,
                        message=f"检测到计划幻觉，正在按源图纠偏重规划 {page.filename}...",
                    )
                    await self.analyze_pages(
                        [idx],
                        cancel_event=cancel_event,
                        auto_understand=False,
                        force=True,
                        extra_guidance=(
                            "QA DETECTED PLAN_HALLUCINATION (source pixels disagree with prior plan). "
                            "Re-observe <image1> strictly and correct: " + "; ".join(feedback_lines[:6])
                        ),
                        batch_size=1,
                    )
                    if not page.gate_blocked and page.status != "blocked" and page.edit_prompt.strip():
                        replanned_renders.append(idx)
                        details[str(idx)] = {"status": "queued_replan_rerender", "action": action}
                        continue
                page.verification_status = "needs_review"
                needs_review.append(idx)
                details[str(idx)] = {"status": "needs_review", "action": action, "reason": "重规划预算耗尽或门禁未过"}
            elif action == "resolve_memory":
                char_targets = sorted(
                    {
                        a.char_id
                        for fa in fail_audits
                        for pm in page.panel_breakdown
                        if pm.panel_index == fa.panel_index
                        for a in pm.actors
                        if a.char_id and a.char_id not in locked_char_ids
                    }
                )
                if char_targets and not _already_attempted(page, cur_hash, action):
                    _record_attempt(page, cur_hash, action, "memory")
                    await self.resolve_cast_conflicts(char_ids=char_targets, cancel_event=cancel_event)
                    for dep_pg in self.manifest.pages:
                        if any(a.char_id in set(char_targets) for pm in dep_pg.panel_breakdown for a in pm.actors):
                            _invalidate_page_verification(dep_pg)
                page.verification_status = "needs_review"
                needs_review.append(idx)
                details[str(idx)] = {"status": "needs_review", "action": action, "reason": "已触发角色记忆重核，待确认后重绘"}
            elif action == "gpu_repair_panel":
                failed_panels = [a.panel_index for a in fail_audits if a.panel_index > 0]
                if failed_panels and not _already_attempted(page, cur_hash, action):
                    _record_attempt(page, cur_hash, action, "render")
                    panel_repairs.append((idx, failed_panels))
                    details[str(idx)] = {"status": "queued_panel_repair", "panels": failed_panels}
                else:
                    page.verification_status = "needs_review"
                    needs_review.append(idx)
                    details[str(idx)] = {"status": "needs_review", "action": action, "reason": "局部修复预算耗尽"}
            elif action == "gpu_reroll_candidates":
                if not _already_attempted(page, cur_hash, action):
                    _record_attempt(page, cur_hash, action, "render")
                    full_rerolls.append(idx)
                    details[str(idx)] = {"status": "queued_full_reroll", "action": action}
                else:
                    page.verification_status = "needs_review"
                    needs_review.append(idx)
                    details[str(idx)] = {"status": "needs_review", "action": action, "reason": "抽卡预算耗尽"}
            else:
                page.verification_status = "needs_review"
                needs_review.append(idx)
                details[str(idx)] = {
                    "status": "needs_review",
                    "action": action,
                    "reason": "检测到需人工复核缺陷或审片不确定",
                    "audits": [a.model_dump() for a in audits],
                }
        self.manifest.save()

        # Phase B: SINGLE VRAM handoff -> ComfyUI batch healing -> SINGLE /free!
        reroll_n = max(2, min(3, int(max_reroll_candidates)))
        healed_panel_pages: list[int] = []
        healed_full_pages: list[int] = []
        healed_replan_pages: list[int] = []

        if replanned_renders:
            self._emit_status(
                type="stage",
                stage="qa_rerender_replanned",
                message=f"正在按纠偏后的计划重绘 {len(replanned_renders)} 页...",
            )
            await self.render_pages(replanned_renders, cancel_event=cancel_event, force=True)
            healed_replan_pages.extend(replanned_renders)

        if panel_repairs or full_rerolls:
            probe = await self.comfy.probe()
            if not probe["ok"]:
                raise RuntimeError(f"ComfyUI unreachable for QA healing: {probe['error']}")
            comfy_url = probe["url"]
            models = (
                auto_select_models(probe["object_info"], self.config)
                if self.config.workflow_preset != "custom"
                else None
            )
            has_cache = bool(probe.get("has_qwen21_cache"))
            unloaded = await self.vlm.unload_vram()
            if not unloaded:
                raise RuntimeError(
                    "VLM VRAM unload could not be confirmed; blocking QA Phase B ComfyUI batch."
                )
            try:
                for idx, f_panels in panel_repairs:
                    if cancel_event and cancel_event.is_set():
                        raise asyncio.CancelledError("QA repair cancelled.")
                    page = self.manifest.pages[idx]
                    self._emit_status(
                        type="stage",
                        stage="qa_repair",
                        index=idx,
                        message=f"正在定向修复 {page.filename} 的失败格 {f_panels}...",
                    )
                    try:
                        await self.repair_panels(
                            idx,
                            f_panels,
                            cancel_event=cancel_event,
                            manage_vram=False,
                            comfy_url_override=comfy_url,
                            models_override=models,
                            has_cache_node=has_cache,
                        )
                        healed_panel_pages.append(idx)
                    except Exception as exc:
                        page.verification_status = "failed"
                        failed.append(idx)
                        details[str(idx)] = {"status": "repair_error", "error": str(exc)}

                for idx in full_rerolls:
                    if cancel_event and cancel_event.is_set():
                        raise asyncio.CancelledError("QA reroll cancelled.")
                    page = self.manifest.pages[idx]
                    self._emit_status(
                        type="stage",
                        stage="qa_reroll",
                        index=idx,
                        message=f"正在为 {page.filename} 自动追加 {reroll_n} 张候选捞图...",
                    )
                    try:
                        await self.render_page_candidates(
                            idx,
                            count=reroll_n,
                            cancel_event=cancel_event,
                            manage_vram=False,
                            comfy_url_override=comfy_url,
                            models_override=models,
                            has_cache_node=has_cache,
                        )
                        healed_full_pages.append(idx)
                    except Exception as exc:
                        page.verification_status = "failed"
                        failed.append(idx)
                        details[str(idx)] = {"status": "reroll_error", "error": str(exc)}
            finally:
                await self.comfy.free_vram(comfy_url)

        # Phase C: VLM style-aware ranking (filtered strictly to current plan_hash + lang!) & final re-audit.
        for idx in healed_full_pages:
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("QA ranking cancelled.")
            page = self.manifest.pages[idx]
            cur_plan_h = compute_plan_hash(page)
            recent_cands = [
                c
                for c in (page.candidates or [])
                if (c.final_path or c.clean_path)
                and (not c.plan_hash or c.plan_hash == cur_plan_h)
                and (not c.language or c.language == lang)
            ][-4:]
            cand_paths = [
                Path(c.final_path if (c.final_path and Path(c.final_path).exists()) else c.clean_path)
                for c in recent_cands
            ]
            # Preserve prior valid output until winning candidate passes re-audit.
            prev_sel = page.selected_candidate
            if len(cand_paths) >= 2:
                self._emit_status(
                    type="stage",
                    stage="qa_rank",
                    index=idx,
                    message=f"VLM 正在 2×2 对比优选 {page.filename} 的最佳候选...",
                )
                await self._wait_for_external_gpu_lease(cancel_event=cancel_event)
                rank = await self.vlm.rank_candidates(
                    source_path=Path(page.source_path),
                    candidate_paths=cand_paths,
                    expected_summary=page.scene_summary or page.edit_prompt[:160],
                    style_id=style_obj.id,
                    style_directive=style_obj.style_directive,
                )
                slot = int(rank.get("best_index", 0))
                chosen_cand = recent_cands[slot] if 0 <= slot < len(recent_cands) else recent_cands[0]
                self.select_page_candidate(idx, chosen_cand.index, lock_after=False)
                details.setdefault(str(idx), {})["ranking"] = rank
            elif len(recent_cands) == 1:
                self.select_page_candidate(idx, recent_cands[0].index, lock_after=False)

            re_audits = await self.audit_page_panels(idx, cancel_event=cancel_event)
            if page.verification_status == "verified":
                healed.append(idx)
                verified.append(idx)
                details.setdefault(str(idx), {})["final_status"] = "healed_verified"
            else:
                if prev_sel is not None and any(c.index == prev_sel for c in page.candidates):
                    self.select_page_candidate(idx, prev_sel, lock_after=False)
                if page.verification_status == "failed":
                    failed.append(idx)
                    details.setdefault(str(idx), {})["final_status"] = "failed"
                else:
                    needs_review.append(idx)
                    details.setdefault(str(idx), {})["final_status"] = "needs_review"
            details.setdefault(str(idx), {})["re_audits"] = [a.model_dump() for a in re_audits]

        for idx in [*healed_panel_pages, *healed_replan_pages]:
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("QA re-audit cancelled.")
            page = self.manifest.pages[idx]
            re_audits = await self.audit_page_panels(idx, cancel_event=cancel_event)
            if page.verification_status == "verified":
                healed.append(idx)
                verified.append(idx)
                details.setdefault(str(idx), {})["final_status"] = "healed_verified"
            elif page.verification_status == "failed":
                failed.append(idx)
                details.setdefault(str(idx), {})["final_status"] = "failed"
            else:
                needs_review.append(idx)
                details.setdefault(str(idx), {})["final_status"] = "needs_review"
            details.setdefault(str(idx), {})["re_audits"] = [a.model_dump() for a in re_audits]

        self.manifest.save()
        return {
            "verified": sorted(set(verified)),
            "healed": sorted(set(healed)),
            "failed": sorted(set(failed)),
            "needs_review": sorted(set(needs_review)),
            "skipped_locked": sorted(set(skipped_locked)),
            "details": details,
        }

    def build_quality_report(self) -> dict[str, Any]:
        """Build a live hash-verified quality summary across the current project."""
        by_status: dict[str, list[int]] = {
            "verified": [],
            "failed": [],
            "needs_review": [],
            "unverified": [],
        }
        defect_counts: dict[str, int] = {}
        done_pages: list[int] = []
        locked_pages: list[int] = []
        blocked_pages: list[int] = []
        for p in self.manifest.pages:
            if p.status == "done":
                done_pages.append(p.index)
            if p.gate_blocked or p.status == "blocked":
                blocked_pages.append(p.index)
            if p.locked:
                locked_pages.append(p.index)
            st, _reasons = evaluate_page_verification(p, self.manifest, lang=self.manifest.target_language)
            by_status.setdefault(st, []).append(p.index)
            if p.page_audit:
                for d in p.page_audit.defects:
                    defect_counts[d.code] = defect_counts.get(d.code, 0) + 1
            for aud in (p.panel_audits or {}).values():
                for d in aud.defects:
                    defect_counts[d.code] = defect_counts.get(d.code, 0) + 1

        gender_conflicts = [
            {
                "char_id": ch.char_id,
                "canonical_name": ch.canonical_name,
                "chapter_ids": list(ch.chapter_ids),
                "gender_and_pronouns": ch.gender_and_pronouns,
                "evidence_quotes": list(ch.evidence_quotes[:4]),
            }
            for ch in (self.manifest.book_memory.characters or [])
            if ch.gender_status == "conflict"
        ]
        return {
            "total_pages": len(self.manifest.pages),
            "done_count": len(done_pages),
            "blocked_count": len(blocked_pages),
            "blocked_pages": blocked_pages,
            "locked_count": len(locked_pages),
            "locked_pages": locked_pages,
            "verification_counts": {k: len(v) for k, v in by_status.items()},
            "pages_by_verification": by_status,
            "defect_counts": defect_counts,
            "gender_conflicts": gender_conflicts,
            "understanding_complete": bool(self.manifest.book_memory.understanding_complete),
        }

    async def auto_convert(
        self,
        page_indices: list[int],
        cancel_event: asyncio.Event | None = None,
        auto_understand: bool = True,
        context_indices: list[int] | None = None,
        force: bool = False,
        extra_guidance: str = "",
        verify_qa: bool = False,
        max_reroll_candidates: int = 3,
    ) -> dict[str, Any] | None:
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
        if verify_qa:
            return await self.verify_and_heal_pages(
                page_indices,
                max_reroll_candidates=max_reroll_candidates,
                cancel_event=cancel_event,
            )
        return None

    def set_page_locked(self, page_index: int, locked: bool) -> PageRecord:
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        page.locked = bool(locked)
        self.manifest.save()
        return page

    def _typeset_base_to_path(self, page_index: int, base_path: Path, out_file: Path, lang: str) -> TextComposeResult:
        page = self.manifest.pages[page_index]
        src_path = Path(page.source_path)
        panel_bboxes: list[list[int]] = []
        if src_path.exists():
            try:
                panel_bboxes = [list(dp.bbox) for dp in self._detect_page_layout_with_overlays(src_path, page).as_detected_panels()]
            except Exception:
                panel_bboxes = []

        same_lang, _detected_src = self._is_same_language_for_page(page, lang)
        seed_boxes = page.bubble_boxes or [
            list(b.bbox) for b in page.bubbles if b.render and b.bubble_type != "sfx"
        ]
        res = compose_page_text(
            source_path=src_path if src_path.exists() else None,
            base_image_path=base_path,
            output_path=out_file,
            bubbles=page.bubbles,
            seed_boxes=seed_boxes or None,
            target_language=lang,
            text_mode=self.manifest.text_mode.value,
            same_language=same_lang,
            bubbles_user_edited=page.bubbles_user_edited,
            custom_font_path=self.config.font_path,
            panel_bboxes=panel_bboxes or None,
        )
        page.last_text_compose = res
        return res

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

        # Keep panel artifact lineage strictly matched to the selected candidate!
        if cand.panel_artifacts:
            page.panel_artifacts = {
                int(k): v.model_copy(deep=True)
                for k, v in cand.panel_artifacts.items()
            }
        else:
            page.panel_artifacts = {}
        page.panel_audits = {}

        page.seed = cand.seed
        page.selected_candidate = candidate_index
        _invalidate_page_verification(page)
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
        *,
        manage_vram: bool = True,
        comfy_url_override: str = "",
        models_override: Any = None,
        has_cache_node: bool = False,
    ) -> list[PageCandidate]:
        """Generate N seed-distinct candidates using unified RenderSpec and Pre-Render Gate."""
        if not (0 <= page_index < len(self.manifest.pages)):
            raise IndexError(f"Page index out of range: {page_index}")
        page = self.manifest.pages[page_index]
        if page.locked:
            raise ValueError("当前页面已锁定，请先解锁再抽卡。")
        if not page.edit_prompt.strip():
            raise ValueError("当前页面尚未规划提示词，请先规划后再抽候选。")

        src_path = Path(page.source_path)
        text_mode = self.manifest.text_mode
        lang = self.manifest.target_language
        backend_caps = infer_backend_capabilities(self.config)
        detected_panels: list[DetectedPanel] = []
        if (
            self.config.panel_by_panel
            and page.page_role not in NON_STORY_ROLES
            and text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES
        ):
            detected_panels = self._detect_page_layout_with_overlays(src_path, page).as_detected_panels()

        # Gate check BEFORE any ComfyUI call (candidate generation cannot bypass Gate!).
        gate = validate_director_plan(self.manifest.book_memory, page, detected_panels, backend=backend_caps)
        if not gate.passed:
            raise ValueError(f"Pre-render gate blocked candidate generation: {gate.summary_text()}")

        n = max(1, min(8, int(count)))
        safe_lang = re.sub(r"[^\w\-]+", "_", lang) or "zh-CN"
        stem = Path(page.filename).stem

        if comfy_url_override:
            comfy_url = comfy_url_override
            models = models_override
            use_cache_flag = has_cache_node
        else:
            probe = await self.comfy.probe()
            if not probe["ok"]:
                raise RuntimeError(f"ComfyUI unreachable: {probe['error']}")
            comfy_url = probe["url"]
            models = (
                None
                if self.config.workflow_preset == "custom"
                else auto_select_models(probe["object_info"], self.config)
            )
            use_cache_flag = bool(probe.get("has_qwen21_cache"))

        if manage_vram:
            unloaded = await self.vlm.unload_vram()
            if not unloaded:
                raise RuntimeError(
                    "VLM VRAM unload could not be confirmed; blocking candidate generation."
                )

        cand_dir = Path(self.manifest.output_dir) / "pages_candidates" / f"{page_index:04d}_{stem}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        src_sha = page.sha256 or sha256_file(src_path)
        layout_hash = compute_layout_hash(detected_panels)
        plan_hash = compute_plan_hash(page)

        existing_candidates = [
            c
            for c in (page.candidates or [])
            if (c.clean_path and Path(c.clean_path).exists())
            or (c.final_path and Path(c.final_path).exists())
        ]
        had_existing_output = bool(page.active_output_for(lang, text_mode))

        if existing_candidates:
            base_seed = max(c.seed for c in existing_candidates) + 17
        elif had_existing_output and page.seed is not None:
            base_seed = int(page.seed) + 17
        elif page.seed is not None:
            base_seed = int(page.seed)
        else:
            base_seed = int(self.config.base_seed) + page_index * 100

        if had_existing_output and not existing_candidates:
            base_clean_path = ""
            if page.clean_output_path and Path(page.clean_output_path).exists():
                dst_c0 = cand_dir / "cand_0_clean.png"
                shutil.copyfile(page.clean_output_path, dst_c0)
                base_clean_path = str(dst_c0)
            base_final_path = ""
            active_out = page.active_output_for(lang, text_mode)
            if active_out and Path(active_out).exists():
                dst_f0 = cand_dir / f"cand_0_final_{safe_lang}.png"
                shutil.copyfile(active_out, dst_f0)
                base_final_path = str(dst_f0)
            existing_candidates.append(
                PageCandidate(
                    index=0,
                    seed=int(page.seed) if page.seed is not None else 0,
                    clean_path=base_clean_path,
                    final_path=base_final_path,
                    panel_artifacts={k: v.model_copy(deep=True) for k, v in (page.panel_artifacts or {}).items()},
                    plan_hash=plan_hash,
                    language=lang,
                    text_mode=text_mode.value,
                    elapsed_s=float(page.elapsed_comfy_s or 0.0),
                    label="原结果",
                )
            )
            page.selected_candidate = 0

        next_idx = max((c.index for c in existing_candidates), default=-1) + 1
        new_candidates: list[PageCandidate] = []
        page.candidates = list(existing_candidates)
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

                cand_idx = next_idx + k
                clean_file = cand_dir / f"cand_{cand_idx}_clean.png"
                final_file = cand_dir / f"cand_{cand_idx}_final_{safe_lang}.png"
                cand_panel_artifacts: dict[int, PanelArtifact] = {}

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
                        spec = compile_render_spec(
                            source_hash=src_sha,
                            region_id=f"p{dp.panel_index:02d}",
                            layout_hash=layout_hash,
                            plan_hash=plan_hash,
                            prompt=bound,
                            negative_prompt=p_neg,
                            config=self.config,
                            models=models,
                            resolution=int(self.config.resolution),
                            seed=cand_seed + p_i,
                            use_cache_node=use_cache_flag,
                            filename_prefix=f"manga_remake/cand_{self.manifest.project_id}_{page_index:04d}_{cand_idx}_p{dp.panel_index}",
                        )
                        await self._wait_for_external_gpu_lease(cancel_event)
                        p_bytes, _meta = await self.comfy.execute_workflow(
                            comfy_url,
                            build_workflow_from_spec(spec, page_image_name=panel_uploads[dp.panel_index]),
                            on_progress=_on_prog,
                            cancel_event=cancel_event,
                            on_prompt_submitted=self._on_prompt_submitted,
                        )
                        cp_file = cand_dir / f"cand_{cand_idx}_p{dp.panel_index:02d}.png"
                        cp_tmp = cp_file.with_suffix(".png.tmp")
                        cp_tmp.write_bytes(p_bytes)
                        os.replace(cp_tmp, cp_file)
                        cand_panel_artifacts[dp.panel_index] = PanelArtifact(
                            panel_index=dp.panel_index,
                            image_path=str(cp_file),
                            image_sha256=sha256_bytes(p_bytes),
                            input_hash=spec.input_hash,
                            seed=cand_seed + p_i,
                            audit_status="pending",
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
                        panels=page.panel_breakdown,
                        memory=self.manifest.book_memory,
                        has_scene_anchor=False,
                        backend=backend_caps,
                        erase_sfx=(text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES),
                        style_id=self.manifest.style_preset,
                    )
                    clean_neg = sanitize_negative_prompt(page.negative_prompt, page.panel_breakdown)
                    spec = compile_render_spec(
                        source_hash=src_sha,
                        region_id="full_page",
                        layout_hash=layout_hash,
                        plan_hash=plan_hash,
                        prompt=full_prompt,
                        negative_prompt=clean_neg,
                        config=self.config,
                        models=models,
                        resolution=int(full_res),
                        seed=cand_seed,
                        use_cache_node=use_cache_flag,
                        filename_prefix=f"manga_remake/cand_{self.manifest.project_id}_{page_index:04d}_{cand_idx}",
                    )
                    await self._wait_for_external_gpu_lease(cancel_event)
                    img_bytes, _meta = await self.comfy.execute_workflow(
                        comfy_url,
                        build_workflow_from_spec(spec, page_image_name=full_page_uploaded or ""),
                        on_progress=_on_prog,
                        cancel_event=cancel_event,
                        on_prompt_submitted=self._on_prompt_submitted,
                    )
                    tmp_c = clean_file.with_suffix(".png.tmp")
                    tmp_c.write_bytes(img_bytes)
                    os.replace(tmp_c, clean_file)

                if text_mode == TextMode.CLEAN_TEXTLESS:
                    shutil.copyfile(clean_file, final_file)
                else:
                    self._typeset_base_to_path(page_index, clean_file, final_file, lang)

                cand = PageCandidate(
                    index=cand_idx,
                    seed=cand_seed,
                    clean_path=str(clean_file),
                    final_path=str(final_file),
                    panel_artifacts=cand_panel_artifacts,
                    plan_hash=plan_hash,
                    language=lang,
                    text_mode=text_mode.value,
                    elapsed_s=round(time.monotonic() - t0, 2),
                )
                new_candidates.append(cand)
                page.candidates = [*existing_candidates, *new_candidates]
                if k == 0 and not had_existing_output and page.selected_candidate is None:
                    self.select_page_candidate(page_index, cand_idx, lock_after=False)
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
            if manage_vram:
                await self.comfy.free_vram(comfy_url)
