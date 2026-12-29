"""Single authoritative artifact identity, dependency hashing, immutable anchors, and verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

AUDIT_SCHEMA_VERSION = 2
_ANCHOR_KEY_RE = re.compile(r"[^\w:\-]+")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_hash(payload: Any, length: int = 24) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:length]


def make_anchor_key(chapter_id: str, entity_id: str) -> str:
    """Single source of truth for scene/character anchor keys (never double-escape regexes)."""
    ch = _ANCHOR_KEY_RE.sub("_", (chapter_id or "default").strip().lower()).strip("_") or "default"
    ent = _ANCHOR_KEY_RE.sub("_", (entity_id or "").strip().lower()).strip("_")
    if not ent:
        return ""
    return f"{ch}:{ent}"


def compute_region_id(norm_bbox: list[float], source_sha256: str = "") -> str:
    """Geometry-anchored region ID independent of reading-order sorting (prevents P3/P4 drift)."""
    rounded = [round(float(v), 3) for v in (norm_bbox or [])[:4]]
    payload = {"src": (source_sha256 or "")[:16], "bbox": rounded}
    return "r_" + canonical_json_hash(payload, length=10)


def content_upload_name(prefix: str, data_or_path: bytes | Path, suffix: str = ".png") -> str:
    """Content-addressed upload filename preventing silent overwrites in ComfyUI input/."""
    digest = sha256_bytes(data_or_path) if isinstance(data_or_path, (bytes, bytearray)) else sha256_file(data_or_path)
    safe_prefix = re.sub(r"[^\w\-]+", "_", prefix).strip("_") or "img"
    ext = suffix if suffix.startswith(".") else f".{suffix}"
    return f"{safe_prefix}_{digest[:16]}{ext}"


def compute_layout_hash(layout: Any) -> str:
    if layout is None:
        return "full_page"
    items_src = (
        getattr(layout, "render_groups", None)
        if hasattr(layout, "render_groups")
        else layout
    )
    if not items_src:
        return "full_page"
    items: list[dict[str, Any]] = []
    for dp in items_src:
        if isinstance(dp, dict):
            entry: dict[str, Any] = {
                "panel_index": int(dp.get("panel_index", dp.get("group_index", 0))),
                "bbox": [int(x) for x in (dp.get("bbox") or [])],
            }
            if dp.get("region_id"):
                entry["region_id"] = str(dp["region_id"])
            items.append(entry)
        else:
            entry = {
                "panel_index": int(getattr(dp, "panel_index", getattr(dp, "group_index", 0))),
                "bbox": [int(x) for x in (getattr(dp, "bbox", None) or [])],
            }
            rid = str(getattr(dp, "region_id", "") or "")
            if rid:
                entry["region_id"] = rid
            items.append(entry)
    return canonical_json_hash(items, length=24)


def compute_plan_hash(page: Any) -> str:
    """Hash every planning field that determines render output semantics."""
    panels_data: list[dict[str, Any]] = []
    for pm in getattr(page, "panel_breakdown", None) or []:
        if hasattr(pm, "model_dump"):
            panels_data.append(pm.model_dump())
        elif isinstance(pm, dict):
            panels_data.append(pm)
    bubbles_data: list[dict[str, Any]] = []
    for b in getattr(page, "bubbles", None) or []:
        if hasattr(b, "model_dump"):
            bubbles_data.append(b.model_dump())
        elif isinstance(b, dict):
            bubbles_data.append(b)
    payload = {
        "page_role": str(getattr(page, "page_role", "story") or "story"),
        "chapter_id": str(getattr(page, "chapter_id", "") or ""),
        "scene_id": str(getattr(page, "scene_id", "") or ""),
        "edit_prompt": str(getattr(page, "edit_prompt", "") or "").strip(),
        "negative_prompt": str(getattr(page, "negative_prompt", "") or "").strip(),
        "color_decisions": dict(getattr(page, "color_decisions", None) or {}),
        "panel_breakdown": panels_data,
        "bubble_boxes": list(getattr(page, "bubble_boxes", None) or []),
        "bubbles": bubbles_data,
    }
    return canonical_json_hash(payload, length=24)


def compute_memory_dependency_hash(memory: Any, chapter_id: str = "") -> str:
    """Real canonical content hash of BookMemory (never merely item counts)."""
    chapters = [
        c.model_dump() if hasattr(c, "model_dump") else c
        for c in (getattr(memory, "chapters", None) or [])
        if (not chapter_id or getattr(c, "chapter_id", "") == chapter_id)
    ]
    scenes = [
        s.model_dump() if hasattr(s, "model_dump") else s
        for s in (getattr(memory, "scenes", None) or [])
        if (not chapter_id or not getattr(s, "chapter_id", "") or getattr(s, "chapter_id", "") == chapter_id)
    ]
    characters = [
        ch.model_dump() if hasattr(ch, "model_dump") else ch
        for ch in (getattr(memory, "characters", None) or [])
        if (
            not chapter_id
            or not getattr(ch, "chapter_ids", None)
            or chapter_id in (getattr(ch, "chapter_ids", None) or [])
        )
    ]
    overrides = [
        ov.model_dump() if hasattr(ov, "model_dump") else ov
        for ov in (getattr(memory, "character_overrides", None) or [])
    ]
    glossary = [
        g.model_dump() if hasattr(g, "model_dump") else g
        for g in (getattr(memory, "glossary", None) or [])
        if (
            not chapter_id
            or not getattr(g, "chapter_ids", None)
            or chapter_id in (getattr(g, "chapter_ids", None) or [])
        )
    ]
    payload = {
        "source_fp": str(getattr(memory, "source_fingerprint", "") or ""),
        "understanding_version": int(getattr(memory, "understanding_version", 1) or 1),
        "book_title": str(getattr(memory, "book_title", "") or ""),
        "source_language": str(getattr(memory, "source_language", "") or ""),
        "manual_notes": str(getattr(memory, "manual_notes", "") or ""),
        "chapters": chapters,
        "scenes": scenes,
        "characters": characters,
        "overrides": overrides,
        "glossary": glossary,
    }
    return canonical_json_hash(payload, length=24)


class VerificationStamp(BaseModel):
    """Immutable cryptographic proof tying QA verdicts to exact reviewed bytes & inputs."""

    source_sha256: str = ""
    layout_hash: str = ""
    plan_hash: str = ""
    memory_dependency_hash: str = ""
    render_input_hash: str = ""
    artifact_hashes: dict[int, str] = Field(default_factory=dict)
    clean_sha256: str = ""
    final_sha256: str = ""
    reviewed_layer: Literal["panel", "clean", "final", "composite"] = "final"
    reviewed_sha256: str = ""
    language: str = ""
    text_mode: str = ""
    audit_schema_version: int = AUDIT_SCHEMA_VERSION
    covered_region_ids: list[int] = Field(default_factory=list)
    text_complete: bool = True
    stamped_at: float = Field(default_factory=time.time)


class VerifiedAnchor(BaseModel):
    """Immutable content-addressed visual anchor promoted only after verified QA pass."""

    key: str
    kind: Literal["character", "scene"]
    snapshot_path: str
    image_sha256: str
    source_page_index: int
    source_panel_index: int
    actor_ids: list[str] = Field(default_factory=list)
    memory_dependency_hash: str = ""
    plan_hash: str = ""
    created_at: float = Field(default_factory=time.time)


def snapshot_immutable_anchor(output_dir: Path, src_image_path: Path) -> tuple[Path, str]:
    """Copy a verified anchor image into a content-addressed file that later renders never overwrite."""
    digest = sha256_file(src_image_path)
    anchors_dir = output_dir / "anchors" / "verified"
    anchors_dir.mkdir(parents=True, exist_ok=True)
    dst = anchors_dir / f"{digest[:24]}.png"
    if not dst.exists() or sha256_file(dst) != digest:
        tmp = dst.with_suffix(".png.tmp")
        shutil.copyfile(src_image_path, tmp)
        os.replace(tmp, dst)
    return dst, digest


def is_anchor_valid(anchor: VerifiedAnchor | None, expected_memory_hash: str = "") -> bool:
    """Verify an immutable anchor still exists on disk with matching SHA-256 and memory dependency."""
    if anchor is None or not anchor.snapshot_path or not anchor.image_sha256:
        return False
    p = Path(anchor.snapshot_path)
    if not p.exists():
        return False
    try:
        if sha256_file(p) != anchor.image_sha256:
            return False
    except OSError:
        return False
    if expected_memory_hash and anchor.memory_dependency_hash and anchor.memory_dependency_hash != expected_memory_hash:
        return False
    return True


def evaluate_page_verification(
    page: Any,
    manifest: Any,
    *,
    layout: list[Any] | None = None,
    lang: str | None = None,
) -> tuple[str, list[str]]:
    """Single authoritative evaluation of whether a page's current output is truly verified.

    Returns ``(status, reasons)`` where status is one of
    ``'verified' | 'failed' | 'needs_review' | 'unverified'``.
    """
    reasons: list[str] = []
    raw_status = str(getattr(page, "verification_status", "unverified") or "unverified")
    if raw_status == "failed":
        return "failed", ["page marked failed by last audit"]
    if raw_status == "needs_review":
        return "needs_review", ["page marked needs_review by last audit"]

    stamp: VerificationStamp | None = getattr(page, "verification_stamp", None)
    if raw_status != "verified" or stamp is None:
        return "unverified", ["no valid verification_stamp"]

    text_mode = getattr(manifest, "text_mode", None)
    mode_val = text_mode.value if hasattr(text_mode, "value") else str(text_mode or "")
    use_lang = lang or str(getattr(manifest, "target_language", "") or "")

    # Check source file integrity.
    src_path_str = str(getattr(page, "source_path", "") or "")
    if not src_path_str or not Path(src_path_str).exists():
        return "unverified", ["source image missing"]
    if stamp.source_sha256:
        try:
            cur_src_sha = sha256_file(Path(src_path_str))
        except OSError:
            return "unverified", ["source image unreadable"]
        if cur_src_sha != stamp.source_sha256:
            return "unverified", ["source_sha256 mismatch"]

    # Check plan hash (any prompt/panel/bubble edit invalidates immediately).
    cur_plan_hash = compute_plan_hash(page)
    if not stamp.plan_hash or stamp.plan_hash != cur_plan_hash:
        return "unverified", ["plan_hash changed since verification"]

    # Check BookMemory dependency hash when stamped.
    bm = getattr(manifest, "book_memory", None)
    if bm is not None and stamp.memory_dependency_hash:
        cur_mem_hash = compute_memory_dependency_hash(bm, str(getattr(page, "chapter_id", "") or ""))
        if cur_mem_hash != stamp.memory_dependency_hash:
            return "unverified", ["memory_dependency_hash changed since verification"]

    # Check layout hash when caller supplies current layout and stamp recorded one.
    if layout is not None and stamp.layout_hash:
        cur_layout_hash = compute_layout_hash(layout)
        if cur_layout_hash != stamp.layout_hash:
            return "unverified", ["layout_hash changed since verification"]

    # Check panel-level coverage when multi-panel layout / artifacts exist.
    panel_artifacts: dict[int, Any] = dict(getattr(page, "panel_artifacts", None) or {})
    panel_audits: dict[int, Any] = dict(getattr(page, "panel_audits", None) or {})
    if layout is not None and len(layout) >= 2 and panel_artifacts:
        expected_ids = {int(getattr(dp, "panel_index", 0)) for dp in layout}
        covered_ids = {int(x) for x in (stamp.covered_region_ids or [])}
        if covered_ids != expected_ids:
            return "unverified", [f"partial audit coverage {sorted(covered_ids)} != {sorted(expected_ids)}"]
        for p_idx in sorted(expected_ids):
            art = panel_artifacts.get(p_idx)
            if art is None or not getattr(art, "image_path", "") or not Path(art.image_path).exists():
                return "unverified", [f"missing panel artifact P{p_idx}"]
            expected_sha = str(stamp.artifact_hashes.get(p_idx) or getattr(art, "image_sha256", "") or "")
            if not expected_sha or sha256_file(Path(art.image_path)) != expected_sha:
                return "unverified", [f"panel artifact SHA mismatch P{p_idx}"]
            aud = panel_audits.get(p_idx)
            if aud is None or getattr(aud, "verdict", "") != "pass":
                return "unverified", [f"panel audit not pass for P{p_idx}"]
    elif panel_artifacts:
        for p_idx, art in panel_artifacts.items():
            aud = panel_audits.get(p_idx)
            if aud is None or getattr(aud, "verdict", "") != "pass":
                return "unverified", [f"panel audit not pass for P{p_idx}"]
            if not getattr(art, "image_path", "") or not Path(art.image_path).exists():
                return "unverified", [f"missing panel artifact P{p_idx}"]
            if stamp.artifact_hashes.get(p_idx) and sha256_file(Path(art.image_path)) != stamp.artifact_hashes[p_idx]:
                return "unverified", [f"panel artifact SHA mismatch P{p_idx}"]
    else:
        page_audit = getattr(page, "page_audit", None)
        if page_audit is None or getattr(page_audit, "verdict", "") != "pass":
            return "unverified", ["full-page audit verdict is not pass"]

    # Check active output matches stamped hash and text layer completeness.
    active_out = page.active_output_for(use_lang, text_mode) if hasattr(page, "active_output_for") else ""
    if not active_out or not Path(active_out).exists():
        return "unverified", ["active output missing"]
    active_sha = sha256_file(Path(active_out))

    if mode_val == "clean_textless":
        if not stamp.clean_sha256 or active_sha != stamp.clean_sha256:
            return "unverified", ["clean_sha256 mismatch"]
    else:
        # Check per-language stamp when switching languages.
        per_lang = dict(getattr(page, "final_verification_stamps", None) or {})
        eff_stamp = per_lang.get(use_lang) or (stamp if stamp.language in ("", use_lang) else None)
        if eff_stamp is None:
            return "unverified", [f"no verification stamp for language {use_lang}"]
        if not eff_stamp.text_complete:
            return "unverified", ["text layer incomplete or overflowed"]
        if not eff_stamp.final_sha256 or active_sha != eff_stamp.final_sha256:
            return "unverified", ["final_sha256 mismatch"]
        if eff_stamp.reviewed_layer == "clean" and eff_stamp.final_sha256 != eff_stamp.reviewed_sha256:
            # Clean image was reviewed; require explicit text_complete and matching clean_sha256 too.
            clean_p = str(getattr(page, "clean_output_path", "") or "")
            if not clean_p or not Path(clean_p).exists():
                return "unverified", ["clean base missing for clean-reviewed stamp"]
            if sha256_file(Path(clean_p)) != eff_stamp.clean_sha256:
                return "unverified", ["clean_sha256 mismatch under final stamp"]

    # Check legacy verified_output_sha256 consistency.
    legacy_sha = str(getattr(page, "verified_output_sha256", "") or "")
    if legacy_sha and stamp.language in ("", use_lang) and active_sha != legacy_sha:
        return "unverified", ["verified_output_sha256 mismatch"]

    return "verified", reasons


class ProjectWriteLockError(RuntimeError):
    """Raised when another active process already holds write ownership for a project."""


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


class ProjectWriteLock:
    """Lightweight cross-process exclusive write lock stored at <output_dir>/.project.lock."""

    def __init__(self, output_dir: Path, owner: str = "studio", stale_seconds: float = 3600.0) -> None:
        self.lock_path = Path(output_dir) / ".project.lock"
        self.owner = owner
        self.stale_seconds = stale_seconds
        self._acquired = False

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        for _attempt in range(2):
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                payload = json.dumps(
                    {"pid": os.getpid(), "owner": self.owner, "ts": time.time()},
                    ensure_ascii=False,
                ).encode("utf-8")
                os.write(fd, payload)
                os.close(fd)
                self._acquired = True
                return
            except FileExistsError:
                try:
                    info = json.loads(self.lock_path.read_text(encoding="utf-8"))
                    holder_pid = int(info.get("pid", -1))
                    holder_ts = float(info.get("ts", 0.0))
                except Exception:
                    holder_pid = -1
                    holder_ts = 0.0
                if holder_pid == os.getpid():
                    # Re-entrant inside the same process is allowed only via higher-level job guard;
                    # callers wanting strict single-job rejection check job_task / lock explicitly.
                    raise ProjectWriteLockError(
                        f"Project already locked by current process (pid={holder_pid}, owner={self.owner})."
                    )
                age = time.time() - holder_ts
                # NEVER reclaim a lock held by a live PID solely because it ran past stale_seconds!
                unreadable_stale = holder_pid <= 0 and age > self.stale_seconds
                dead_holder = holder_pid > 0 and not _pid_alive(holder_pid)
                if dead_holder or unreadable_stale:
                    try:
                        self.lock_path.unlink()
                    except OSError:
                        pass
                    continue
                raise ProjectWriteLockError(
                    f"Project is currently locked by another active writer (pid={holder_pid})."
                )
        raise ProjectWriteLockError(f"Could not acquire project lock at {self.lock_path}.")

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            if self.lock_path.exists():
                info = json.loads(self.lock_path.read_text(encoding="utf-8"))
                if int(info.get("pid", -1)) == os.getpid():
                    self.lock_path.unlink()
        except Exception:
            pass
        finally:
            self._acquired = False

    def __enter__(self) -> "ProjectWriteLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
