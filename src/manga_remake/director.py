"""Deterministic Director contract, Pre-Render Gate, prompt compiler, and phase state machine.

Pure Python module: zero network, zero GPU, and zero LLM calls.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from .config import AppConfig
from .memory import (
    NON_STORY_ROLES,
    BookMemory,
    CharacterProfile,
    PanelAudit,
    PanelDetail,
)

DirectorPhase = Literal["PREPARE", "RENDER", "AUDIT", "DONE", "NEEDS_REVIEW"]
RepairAction = Literal["none", "cpu_retypeset", "gpu_repair_panel", "needs_review"]

_PHASE_ALLOWED_TOOLS: dict[DirectorPhase, frozenset[str]] = {
    "PREPARE": frozenset(
        {
            "get_project_overview",
            "query_book_memory",
            "scan_book_pages",
            "update_book_memory",
            "update_character_profile",
            "inspect_page_image",
            "inspect_panel_crop",
            "plan_whole_book",
            "plan_page",
            "update_page_prompt",
            "update_panel_plan",
            "validate_page_gate",
            "translate_page_bubbles",
            "update_page_bubbles",
            "retypeset_page_cpu",
            "render_pages_batch_gpu",
            "finish_task",
        }
    ),
    "RENDER": frozenset(
        {
            "get_project_overview",
            "render_pages_batch_gpu",
        }
    ),
    "AUDIT": frozenset(
        {
            "get_project_overview",
            "query_book_memory",
            "inspect_page_image",
            "inspect_panel_crop",
            "audit_page_panels",
            "update_character_profile",
            "update_panel_plan",
            "update_page_bubbles",
            "retypeset_page_cpu",
            "validate_page_gate",
            "repair_panels_gpu",
            "finish_task",
        }
    ),
    "DONE": frozenset({"finish_task"}),
    "NEEDS_REVIEW": frozenset({"finish_task"}),
}


class BackendCapabilities(BaseModel):
    """Effective runtime capabilities of the active image-generation backend."""

    preset: str = "noctq_v4_hq"
    supports_negative: bool = True
    max_refs: int = 4
    effective_cfg: float = 2.0


def infer_backend_capabilities(config: AppConfig) -> BackendCapabilities:
    """Derive actual conditioning capabilities matching workflow builders."""
    preset = config.workflow_preset
    if preset == "flux3_klein":
        eff_cfg = 1.0 if config.cfg in (2.0, 2.8, 4.0) else float(config.cfg)
        return BackendCapabilities(
            preset=preset,
            supports_negative=eff_cfg > 1.0,
            max_refs=4,
            effective_cfg=eff_cfg,
        )
    if preset == "noctq_v4_hq":
        return BackendCapabilities(
            preset=preset,
            supports_negative=float(config.cfg) > 1.0,
            max_refs=4,
            effective_cfg=float(config.cfg),
        )
    return BackendCapabilities(
        preset=preset,
        supports_negative=True,
        max_refs=1,
        effective_cfg=float(config.cfg),
    )


def extract_gender_tag(gender_str: str) -> Literal["female", "male", "unknown"]:
    low = (gender_str or "").lower()
    has_female = any(tok in low for tok in ("female", "woman", "girl", "she/her", "女"))
    has_male = any(tok in low for tok in ("male", "man", "boy", "he/him", "男")) and not (
        "female" in low and low.replace("female", "").find("male") == -1
    )
    if has_female and not has_male:
        return "female"
    if has_male and not has_female:
        return "male"
    return "unknown"


def _panel_actor_profiles(
    panel: PanelDetail,
    memory: BookMemory,
) -> list[CharacterProfile]:
    profiles: list[CharacterProfile] = []
    seen: set[str] = set()
    for actor in panel.actors:
        if actor.char_id and actor.char_id not in seen:
            prof = memory.character_by_id(actor.char_id)
            if prof is not None:
                profiles.append(prof)
                seen.add(prof.char_id)
    return profiles


def resolve_panel_character_anchor_key(
    ch_prefix: str,
    p_meta: PanelDetail | None,
    book_memory: BookMemory,
) -> str:
    """Resolve a strict ID-first per-panel character anchor key.

    Zero fuzzy substring matching, zero cross-chapter fallback, zero multi-actor
    index-0 grabbing, and zero anchor creation for unregistered/hallucinated names.
    """
    if not ch_prefix or p_meta is None or p_meta.subject_gender == "none":
        return ""

    chapter_chars = book_memory.characters_for_chapter(ch_prefix)
    if not chapter_chars:
        return ""

    matched_profile: CharacterProfile | None = None
    if p_meta.actors:
        if len(p_meta.actors) != 1:
            return ""
        actor = p_meta.actors[0]
        if actor.resolution != "confirmed" or not actor.char_id:
            return ""
        cand = book_memory.character_by_id(actor.char_id)
        if cand is None or ch_prefix not in cand.chapter_ids:
            return ""
        matched_profile = cand
    elif len(p_meta.characters_in_panel) == 1:
        # Strict exact equality fallback for legacy plans lacking panel.actors[].
        needle = p_meta.characters_in_panel[0].strip().lower()
        if not needle:
            return ""
        for ch in chapter_chars:
            exact_keys = {
                ch.char_id.strip().lower(),
                ch.canonical_name.strip().lower(),
                *(a.strip().lower() for a in ch.aliases if a.strip()),
            }
            if needle in exact_keys:
                matched_profile = ch
                break
        if matched_profile is None:
            return ""
    else:
        return ""

    if matched_profile.gender_status == "conflict":
        return ""

    if p_meta.subject_gender in ("female", "male"):
        prof_gender = extract_gender_tag(matched_profile.gender_and_pronouns)
        if prof_gender in ("female", "male") and prof_gender != p_meta.subject_gender:
            return ""

    slug = re.sub(r"[^\w\-]+", "_", matched_profile.char_id.lower()).strip("_")
    if not slug:
        return ""
    return f"{ch_prefix}:{slug}"


class GateIssue(BaseModel):
    page_index: int
    panel_index: int | None = None
    severity: Literal["block", "warn"] = "block"
    code: str
    expected: str = ""
    actual: str = ""
    repair: str = ""


class GateReport(BaseModel):
    passed: bool = True
    issues: list[GateIssue] = Field(default_factory=list)
    disabled_anchors: dict[int, list[str]] = Field(default_factory=dict)

    def blocking_issues(self) -> list[GateIssue]:
        return [i for i in self.issues if i.severity == "block"]

    def summary_text(self) -> str:
        blocks = self.blocking_issues()
        if not blocks:
            return f"Gate PASS ({len(self.issues)} warning(s))"
        parts = [f"P{i.panel_index or '-'}:{i.code}({i.actual or i.expected})" for i in blocks[:5]]
        return f"Gate BLOCK ({len(blocks)} error(s)): " + "; ".join(parts)


def validate_director_plan(
    memory: BookMemory,
    page: Any,
    layout: list[Any],
    backend: BackendCapabilities | None = None,
) -> GateReport:
    """Deterministic Pre-Render Director Gate — pure check with zero GPU/LLM cost."""
    page_idx = int(getattr(page, "index", 0))
    page_role = str(getattr(page, "page_role", "story") or "story")
    chapter_id = str(getattr(page, "chapter_id", "") or "")
    page_prompt = str(getattr(page, "edit_prompt", "") or "").strip()
    panels: list[PanelDetail] = list(getattr(page, "panel_breakdown", []) or [])
    caps = backend or BackendCapabilities()

    issues: list[GateIssue] = []
    disabled_anchors: dict[int, list[str]] = {}

    if page_role in NON_STORY_ROLES or len(layout) < 2:
        if not page_prompt:
            issues.append(
                GateIssue(
                    page_index=page_idx,
                    code="MISSING_PAGE_PROMPT",
                    expected="non-empty page.edit_prompt",
                    actual="empty",
                    repair="plan_page",
                )
            )
        return GateReport(passed=not any(i.severity == "block" for i in issues), issues=issues)

    # Strict 1:1 panel layout <-> breakdown check when panel_breakdown is provided or required.
    expected_indices = [int(getattr(dp, "panel_index", i + 1)) for i, dp in enumerate(layout)]
    actual_indices = [int(p.panel_index) for p in panels]
    if len(panels) != len(layout) or actual_indices != expected_indices:
        issues.append(
            GateIssue(
                page_index=page_idx,
                code="LAYOUT_MISMATCH",
                expected=f"panel_indices={expected_indices}",
                actual=f"panel_indices={actual_indices}",
                repair="plan_page",
            )
        )
        return GateReport(passed=False, issues=issues)

    for p_meta in panels:
        p_idx = int(p_meta.panel_index)
        if not (p_meta.edit_prompt or "").strip():
            issues.append(
                GateIssue(
                    page_index=page_idx,
                    panel_index=p_idx,
                    code="MISSING_PANEL_PROMPT",
                    expected="non-empty panel edit_prompt",
                    actual="empty",
                    repair="update_panel_plan",
                )
            )

        if p_meta.scene_id:
            if memory.scene_by_id(p_meta.scene_id) is None and memory.scenes:
                issues.append(
                    GateIssue(
                        page_index=page_idx,
                        panel_index=p_idx,
                        code="INVALID_SCENE_ID",
                        expected="registered scene_id in BookMemory.scenes",
                        actual=p_meta.scene_id,
                        repair="update_panel_plan",
                    )
                )

        if len(p_meta.actors) > 1:
            disabled_anchors.setdefault(p_idx, []).append("character_anchor")
            issues.append(
                GateIssue(
                    page_index=page_idx,
                    panel_index=p_idx,
                    severity="warn",
                    code="UNSAFE_ANCHOR",
                    expected="single confirmed actor for character anchor",
                    actual=f"{len(p_meta.actors)} actors",
                )
            )

        for actor in p_meta.actors:
            if not actor.char_id:
                continue
            prof = memory.character_by_id(actor.char_id)
            if prof is None:
                issues.append(
                    GateIssue(
                        page_index=page_idx,
                        panel_index=p_idx,
                        code="UNKNOWN_CHAR_ID",
                        expected="existing char_id in BookMemory.characters",
                        actual=actor.char_id,
                        repair="update_panel_plan",
                    )
                )
                continue
            if chapter_id and prof.chapter_ids and chapter_id not in prof.chapter_ids:
                issues.append(
                    GateIssue(
                        page_index=page_idx,
                        panel_index=p_idx,
                        code="CROSS_CHAPTER_CAST",
                        expected=f"chapter_id={chapter_id}",
                        actual=f"{prof.char_id} in {prof.chapter_ids}",
                        repair="update_panel_plan",
                    )
                )
                continue
            if actor.resolution != "confirmed" or prof.gender_status == "conflict":
                disabled_anchors.setdefault(p_idx, []).append("character_anchor")
                issues.append(
                    GateIssue(
                        page_index=page_idx,
                        panel_index=p_idx,
                        severity="warn",
                        code="UNSAFE_ANCHOR",
                        expected="confirmed actor without conflict",
                        actual=f"{prof.char_id}({actor.resolution}/{prof.gender_status})",
                    )
                )

            if len(p_meta.actors) == 1 and actor.resolution == "confirmed":
                prof_g = extract_gender_tag(prof.gender_and_pronouns)
                if (
                    p_meta.subject_gender in ("female", "male")
                    and prof_g in ("female", "male")
                    and prof_g != p_meta.subject_gender
                ):
                    issues.append(
                        GateIssue(
                            page_index=page_idx,
                            panel_index=p_idx,
                            code="CAST_CONFLICT",
                            expected=f"{prof.char_id}:{prof_g}",
                            actual=f"subject_gender={p_meta.subject_gender}",
                            repair="inspect_panel_crop",
                        )
                    )

            low_prompt = (p_meta.edit_prompt or "").lower()
            if prof.life_stage == "high_school_student" and any(
                bad in low_prompt for bad in ("middle-aged", "30s woman", "40s woman", "elderly woman")
            ):
                issues.append(
                    GateIssue(
                        page_index=page_idx,
                        panel_index=p_idx,
                        severity="warn",
                        code="AGE_STAGE_CONFLICT",
                        expected="high_school_student",
                        actual="aging phrase detected in edit_prompt",
                        repair="update_panel_plan",
                    )
                )

        if p_meta.subject_gender == "male" and not caps.supports_negative:
            issues.append(
                GateIssue(
                    page_index=page_idx,
                    panel_index=p_idx,
                    severity="warn",
                    code="NEGATIVE_IGNORED",
                    expected="positive male lock compiled (backend cfg<=1.0 ignores negative_prompt)",
                    actual=f"{caps.preset}(cfg={caps.effective_cfg})",
                )
            )

    passed = not any(i.severity == "block" for i in issues)
    return GateReport(passed=passed, issues=issues, disabled_anchors=disabled_anchors)


_CLOSEUP_MARKERS = (
    "extreme close-up",
    "extreme closeup",
    "close-up",
    "closeup",
    "macro",
    "insert shot",
    "detail shot",
    "tight shot",
    "zoomed in",
)


def _panel_is_closeup(meta: PanelDetail | None) -> bool:
    if meta is None:
        return False
    blob = f"{meta.action or ''} {meta.edit_prompt or ''}".lower()
    return any(tok in blob for tok in _CLOSEUP_MARKERS)


def _valid_pixel_bbox(bbox: list[int] | tuple[int, int, int, int] | None) -> tuple[int, int] | None:
    if not bbox or len(bbox) != 4:
        return None
    w = int(bbox[2]) - int(bbox[0])
    h = int(bbox[3]) - int(bbox[1])
    if w <= 0 or h <= 0:
        return None
    return w, h


def is_scene_anchor_compatible(
    anchor_bbox: list[int] | tuple[int, int, int, int] | None,
    cur_bbox: list[int] | tuple[int, int, int, int] | None,
    anchor_meta: PanelDetail | None,
    cur_meta: PanelDetail | None,
    anchor_actors: list[str] | None = None,
    cur_actors: list[str] | None = None,
) -> bool:
    """Block <image2> scene-anchor injection when actor set, framing, aspect ratio, or scale differs."""
    if anchor_actors:
        if not cur_actors:
            return False
        if not (set(anchor_actors) <= set(cur_actors)):
            return False

    if _panel_is_closeup(cur_meta) or _panel_is_closeup(anchor_meta):
        return False

    size_a = _valid_pixel_bbox(anchor_bbox)
    size_b = _valid_pixel_bbox(cur_bbox)
    if size_a is not None and size_b is not None:
        wa, ha = size_a
        wb, hb = size_b
        ar_a = wa / max(1, ha)
        ar_b = wb / max(1, hb)
        if max(ar_a / max(1e-6, ar_b), ar_b / max(1e-6, ar_a)) > 1.45:
            return False
        area_a = wa * ha
        area_b = wb * hb
        if max(area_a / max(1, area_b), area_b / max(1, area_a)) > 2.2:
            return False

    return True


_SFX_ERASURE_DIRECTIVE = (
    "SFX & OVERLAY ERASURE: Completely erase all floating Japanese/Chinese sound-effect calligraphy "
    "(kana/kanji SFX), diamond SFX boxes, speech bubbles, speed/tremble lines, and page numbers from <image1> — "
    "restore clean unmarked bare skin, plain solid fabric, empty hands, and empty natural background underneath. "
    "NEVER turn SFX ink strokes into real objects (scissors, tools), skin tattoos, body paint, or printed logos/emblems."
)


_PHOTOREALISM_LOCK_DIRECTIVE = (
    "PHOTOREALISM LOCK: 100% authentic live-action 35mm movie photography of real human actors — "
    "completely replace ALL 2D manga line art, drawn anime eyes, cel shading, and flat comic faces "
    "with real human facial anatomy, realistic eyes, natural skin pores, and film grain "
    "(NEVER keep cartoon/anime faces or ink outlines)."
)

_ANATOMY_INTEGRITY_DIRECTIVE = (
    "ANATOMY INTEGRITY LOCK: Complete, naturally connected intact human anatomy, limbs, hands, "
    "and feet strictly faithful to <image1> — never sever, detach, float, or fuse body parts."
)

_EXPOSURE_LOCK_DIRECTIVE = (
    "EXPOSURE LOCK: Balanced, well-lit film exposure with indoor ceiling lights ON or natural "
    "daylight and readable realistic shadows — avoid lights-off pitch darkness or heavy black "
    "vignette, and avoid washed-out flat white comic shading."
)

_NIGHT_OR_DARK_RE = re.compile(
    r"\b(?:night street|night exterior|outdoor.{0,20}night|at night|nighttime|midnight|blackout|pitch dark|lights (?:turned )?off|power out)\b",
    re.IGNORECASE,
)


def _is_explicit_night_or_blackout(base_prompt: str, panel: PanelDetail | None) -> bool:
    blob = base_prompt or ""
    if panel is not None:
        blob = f"{blob} {panel.location or ''} {panel.lighting or ''}"
    return bool(_NIGHT_OR_DARK_RE.search(blob))


def compile_panel_prompt(
    base_prompt: str,
    *,
    panel: PanelDetail | None = None,
    memory: BookMemory | None = None,
    has_scene_anchor: bool = False,
    has_char_anchor: bool = False,
    same_role_as_image2: str = "",
    backend: BackendCapabilities | None = None,
    erase_sfx: bool = False,
    style_id: str = "",
) -> str:
    """Compile final per-panel prompt with actor-scoped positive identity/age locks and safe ref bindings."""
    caps = backend or BackendCapabilities()
    notes: list[str] = []

    if erase_sfx:
        notes.append(_SFX_ERASURE_DIRECTIVE)

    if style_id in ("cinematic_live_action", "japanese_film_drama"):
        notes.append(_PHOTOREALISM_LOCK_DIRECTIVE)

    notes.append(_ANATOMY_INTEGRITY_DIRECTIVE)
    if not _is_explicit_night_or_blackout(base_prompt, panel):
        notes.append(_EXPOSURE_LOCK_DIRECTIVE)

    if panel is not None:
        actor_profs = _panel_actor_profiles(panel, memory) if memory is not None else []
        if panel.subject_gender == "male":
            notes.append(
                "SUBJECT GENDER LOCK: The human subject is MALE (young man/boy, flat chest, masculine jaw and build, "
                "no makeup, NOT a woman or girl)."
            )
        elif len(actor_profs) == 1:
            prof = actor_profs[0]
            g_tag = extract_gender_tag(prof.gender_and_pronouns)
            if g_tag == "male":
                notes.append(
                    "SUBJECT GENDER LOCK: The human subject is MALE (young man/boy, flat chest, masculine jaw and build, "
                    "no makeup, NOT a woman or girl)."
                )
            elif g_tag == "female" and prof.life_stage == "high_school_student":
                notes.append(
                    "SUBJECT AGE & IDENTITY LOCK: Youthful 16-17yo Japanese high school girl with fresh teenage facial structure "
                    "(NOT middle-aged or harsh-featured)."
                )

        if actor_profs and not any(
            extract_gender_tag(p.gender_and_pronouns) == "female" and p.life_stage == "high_school_student"
            for p in actor_profs
        ):
            if any(p.life_stage == "high_school_student" for p in actor_profs) and panel.subject_gender != "female":
                notes.append("AGE LOCK: Youthful high-school-aged character (NOT middle-aged).")

    # Reference bindings strictly bounded by backend.max_refs so prompts never reference absent <image3>.
    if has_scene_anchor and has_char_anchor and caps.max_refs >= 2:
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
            "SCENE CONTINUITY ANCHOR: Use <image2> ONLY as a color/lighting/exposure palette swatch "
            "(consistent outdoor/indoor light, brightness, color temperature, and garment colors) — "
            "NEVER copy <image2>'s camera framing, subject pose, or composition! "
            "100% of framing, crop, anatomy, and pose MUST come strictly from <image1>."
        )

    if not notes:
        return base_prompt.strip()
    return f"{base_prompt.strip()}\n\n" + " ".join(notes)


def compute_panel_input_hash(
    *,
    source_sha256: str,
    bbox: list[int],
    panel_prompt: str,
    negative_prompt: str,
    actor_ids: list[str],
    scene_id: str,
    anchor_hashes: list[str],
    workflow_preset: str,
    model_name: str,
    resolution: int,
    steps: int,
    cfg: float,
    seed: int,
) -> str:
    payload = {
        "src": source_sha256,
        "bbox": bbox,
        "prompt": panel_prompt,
        "neg": negative_prompt,
        "actors": sorted(actor_ids),
        "scene": scene_id,
        "anchors": anchor_hashes,
        "preset": workflow_preset,
        "model": model_name,
        "res": resolution,
        "steps": steps,
        "cfg": round(float(cfg), 4),
        "seed": int(seed),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def map_audit_to_repair_action(audit: PanelAudit) -> RepairAction:
    if audit.verdict == "pass":
        return "none"
    if audit.verdict == "uncertain":
        return "needs_review"
    codes = {d.code for d in audit.defects}
    if not codes:
        return "needs_review"
    if codes <= {"TEXT_OVERFLOW", "TRANSLATION_ERROR"}:
        return "cpu_retypeset"
    if "UNCERTAIN" in codes and len(codes) == 1:
        return "needs_review"
    if codes & {
        "WRONG_CHARACTER",
        "AGE_STAGE_DRIFT",
        "WRONG_ENVIRONMENT",
        "WARDROBE_DRIFT",
        "POSE_OR_PROP_LOSS",
        "LAYOUT_ERROR",
    }:
        return "gpu_repair_panel"
    return "needs_review"


class DirectorRunState(BaseModel):
    """Lightweight deterministic phase & verification state for one Harness run."""

    phase: DirectorPhase = "PREPARE"
    target_pages: list[int] = Field(default_factory=list)
    context_pages: list[int] = Field(default_factory=list)
    pending_panels: list[str] = Field(default_factory=list)
    repair_counts: dict[str, int] = Field(default_factory=dict)
    max_repairs_per_panel: int = 1
    inspected_output_pages: list[int] = Field(default_factory=list)
    verified_pages: list[int] = Field(default_factory=list)
    seen_calls: list[str] = Field(default_factory=list)
    state_version: int = 0

    def allowed_tools(self) -> set[str]:
        return set(_PHASE_ALLOWED_TOOLS.get(self.phase, frozenset({"finish_task"})))

    def bump_state(self) -> None:
        self.state_version += 1
        self.seen_calls.clear()

    def record_inspected_output(self, page_index: int) -> None:
        if page_index not in self.inspected_output_pages:
            self.inspected_output_pages.append(page_index)

    def record_verified_page(self, page_index: int) -> None:
        if page_index not in self.verified_pages:
            self.verified_pages.append(page_index)
        self.record_inspected_output(page_index)

    def can_finish(self, claimed_pages: list[int] | None = None) -> tuple[bool, list[int]]:
        """Derive real verified pages strictly from inspected/audited output state."""
        evidenced = sorted(set(self.verified_pages) | set(self.inspected_output_pages))
        if claimed_pages:
            missing = [int(p) for p in claimed_pages if int(p) not in evidenced]
            if missing:
                return False, [int(p) for p in claimed_pages if int(p) in evidenced]
        if self.target_pages:
            all_covered = all(int(p) in evidenced for p in self.target_pages)
            return all_covered, [p for p in evidenced if p in set(self.target_pages)]
        return True, evidenced

    def compact_status(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "target_pages": self.target_pages,
            "inspected_output_pages": self.inspected_output_pages,
            "verified_pages": self.verified_pages,
            "pending_panels": self.pending_panels,
            "repair_counts": self.repair_counts,
            "allowed_tools": sorted(self.allowed_tools()),
        }
