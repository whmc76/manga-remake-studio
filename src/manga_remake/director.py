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
RepairAction = Literal[
    "none",
    "replan_and_rerender",
    "resolve_memory",
    "cpu_recomposite",
    "cpu_retypeset",
    "gpu_repair_panel",
    "gpu_reroll_candidates",
    "needs_review",
]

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
            "audit_page_panels",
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
            "plan_page",
            "update_character_profile",
            "update_panel_plan",
            "update_page_bubbles",
            "retypeset_page_cpu",
            "validate_page_gate",
            "render_pages_batch_gpu",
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
    has_female = bool(re.search(r"\b(?:female|woman|girl)\b|she/her|女", low))
    has_male = bool(re.search(r"\b(?:male|man|boy)\b|he/him|男", low))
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
    """Deterministic Pre-Render Director Gate — separates layout vs semantic validation."""
    page_idx = int(getattr(page, "index", 0))
    page_role = str(getattr(page, "page_role", "story") or "story")
    chapter_id = str(getattr(page, "chapter_id", "") or "")
    scene_id = str(getattr(page, "scene_id", "") or "")
    page_prompt = str(getattr(page, "edit_prompt", "") or "").strip()
    panels: list[PanelDetail] = list(getattr(page, "panel_breakdown", []) or [])
    caps = backend or BackendCapabilities()

    issues: list[GateIssue] = []
    disabled_anchors: dict[int, list[str]] = {}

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

    # Validate registered chapter_id on ALL pages when a non-empty chapter_id is bound.
    if chapter_id and memory.chapters:
        valid_cids = {c.chapter_id for c in memory.chapters}
        if chapter_id not in valid_cids:
            issues.append(
                GateIssue(
                    page_index=page_idx,
                    code="UNKNOWN_CHAPTER_ID",
                    expected=f"registered chapter_id in {sorted(valid_cids)}",
                    actual=chapter_id,
                    repair="plan_page",
                )
            )

    # Non-story pages (cover / extra / credits / chapter_title / frontispiece / blank):
    # allowed to omit story chapter/scene/actors, BLOCKED if planner attaches bogus story bindings.
    if page_role in NON_STORY_ROLES:
        if scene_id:
            issues.append(
                GateIssue(
                    page_index=page_idx,
                    code="NON_STORY_REGISTRY_BINDING",
                    expected="empty scene_id on non-story page",
                    actual=scene_id,
                    repair="plan_page",
                )
            )
        for p_meta in panels:
            for actor in p_meta.actors:
                if actor.char_id:
                    issues.append(
                        GateIssue(
                            page_index=page_idx,
                            panel_index=int(p_meta.panel_index),
                            code="NON_STORY_REGISTRY_BINDING",
                            expected="no story char_id bindings on non-story page",
                            actual=actor.char_id,
                            repair="plan_page",
                        )
                    )
        return GateReport(passed=not any(i.severity == "block" for i in issues), issues=issues)

    # Story pages: ALWAYS run semantic registry validation (even on unsplit full-page renders!).
    if scene_id and memory.scenes and memory.scene_by_id(scene_id) is None:
        issues.append(
            GateIssue(
                page_index=page_idx,
                code="INVALID_SCENE_ID",
                expected="registered scene_id in BookMemory.scenes",
                actual=scene_id,
                repair="plan_page",
            )
        )

    # Layout 1:1 AND geometry-drift validation applies whenever multi-panel layout or stored plan_layout_hash is active.
    from .artifacts import compute_layout_hash

    plan_lh = str(getattr(page, "plan_layout_hash", "") or "")
    if plan_lh and layout:
        cur_lh = compute_layout_hash(layout)
        if cur_lh != plan_lh:
            issues.append(
                GateIssue(
                    page_index=page_idx,
                    code="LAYOUT_DRIFT",
                    expected=f"layout_hash={plan_lh}",
                    actual=f"layout_hash={cur_lh}",
                    repair="plan_page",
                )
            )
            return GateReport(passed=False, issues=issues)

    if len(layout) >= 2:
        expected_indices = [int(getattr(dp, "panel_index", i + 1)) for i, dp in enumerate(layout)]
        actual_indices = [int(p.panel_index) for p in panels]
        if len(panels) != len(layout) or sorted(actual_indices) != sorted(expected_indices):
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
        # Also verify geometry region_id matches if both carry region_id!
        dp_by_idx = {int(getattr(dp, "panel_index", i + 1)): dp for i, dp in enumerate(layout)}
        for pm in panels:
            dp = dp_by_idx.get(int(pm.panel_index))
            dp_rid = str(getattr(dp, "region_id", "") or "") if dp is not None else ""
            pm_rid = str(getattr(pm, "region_id", "") or "")
            if dp_rid and pm_rid and dp_rid != pm_rid:
                issues.append(
                    GateIssue(
                        page_index=page_idx,
                        panel_index=int(pm.panel_index),
                        code="LAYOUT_DRIFT",
                        expected=f"region_id={dp_rid}",
                        actual=f"region_id={pm_rid}",
                        repair="plan_page",
                    )
                )
                return GateReport(passed=False, issues=issues)

    # Reject verbatim boilerplate copy-paste across panels (>=80 words identical)
    # and stale <image2> prompt references when no style/character reference is active.
    if len(panels) >= 2:
        seen_long: dict[str, int] = {}
        for pm in panels:
            ptxt = " ".join((pm.edit_prompt or "").split())
            if len(ptxt.split()) >= 80:
                norm_key = ptxt.lower()
                if norm_key in seen_long:
                    issues.append(
                        GateIssue(
                            page_index=page_idx,
                            panel_index=int(pm.panel_index),
                            code="BOILERPLATE_PROMPT",
                            expected="unique concise panel-specific edit_prompt (30-75 words)",
                            actual=f"duplicate {len(ptxt.split())}-word prompt matching P{seen_long[norm_key]}",
                            repair="plan_page",
                        )
                    )
                else:
                    seen_long[norm_key] = int(pm.panel_index)

    # Semantic validation for every declared panel (both multi-panel and full-page story plans).
    for p_meta in panels:
        p_idx = int(p_meta.panel_index)
        if "<image2>" in (p_meta.edit_prompt or "").lower():
            issues.append(
                GateIssue(
                    page_index=page_idx,
                    panel_index=p_idx,
                    code="BOILERPLATE_PROMPT",
                    expected="no <image2> inside panel edit_prompt (injected only by render compiler)",
                    actual="contains <image2>",
                    repair="update_panel_plan",
                )
            )
        if len(layout) >= 2 and not (p_meta.edit_prompt or "").strip():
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
                bad in low_prompt for bad in ("middle-aged", "elderly", "aged wrinkles")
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
    "Remove floating speech bubbles and SFX cleanly while preserving real props, signs, and screen UI."
)

_PHOTOREALISM_LOCK_DIRECTIVE = (
    "Render as authentic 35mm live-action photography with natural skin, fabric, and lighting."
)

_ANATOMY_INTEGRITY_DIRECTIVE = (
    "Keep exact pose, framing, anatomy, and proportions from <image1>."
)

_EXPOSURE_LOCK_DIRECTIVE = (
    "Preserve the source scene's lighting mood and readable exposure."
)

_NIGHT_OR_DARK_RE = re.compile(
    r"\b(?:night|nighttime|midnight|noir|moonlit|dim|candle|dark alley|blackout|lights? off|power out)\b|夜|深夜|暗|黒|黑",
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
    panels: list[PanelDetail] | None = None,
    memory: BookMemory | None = None,
    has_scene_anchor: bool = False,
    has_char_anchor: bool = False,
    same_role_as_image2: str = "",
    backend: BackendCapabilities | None = None,
    erase_sfx: bool = False,
    style_id: str = "",
) -> str:
    """Compile final per-panel prompt with neutral, actor-scoped locks and safe ref bindings."""
    caps = backend or BackendCapabilities()
    notes: list[str] = []

    if erase_sfx:
        notes.append(_SFX_ERASURE_DIRECTIVE)

    if style_id in ("cinematic_live_action", "japanese_film_drama"):
        notes.append(_PHOTOREALISM_LOCK_DIRECTIVE)

    notes.append(_ANATOMY_INTEGRITY_DIRECTIVE)
    if not _is_explicit_night_or_blackout(base_prompt, panel):
        notes.append(_EXPOSURE_LOCK_DIRECTIVE)

    if panel is None and panels:
        panel_lines: list[str] = []
        for p in panels[:8]:
            env = (p.indoor_or_outdoor or "").strip()
            loc = (p.location or "").strip()
            lit = (p.lighting or "").strip()
            tag = "|".join(x for x in (env, loc, lit) if x)
            cast_outfits = "; ".join(str(x).strip() for x in (p.characters_and_outfits or [])[:4] if str(x).strip())
            if not cast_outfits and p.characters_in_panel:
                cast_outfits = ", ".join(str(x).strip() for x in p.characters_in_panel[:4] if str(x).strip())
            act = (p.action or "").strip()
            line = f"P{p.panel_index} [{tag}]: {cast_outfits}" if tag else f"P{p.panel_index}: {cast_outfits}"
            if act:
                line = f"{line} — {act}"
            if len(line) > 140:
                line = line[:137].rstrip() + "..."
            panel_lines.append(line)
        if panel_lines:
            notes.append(
                "PER-PANEL CONTINUITY (strictly match each panel in <image1>): "
                + " || ".join(panel_lines)
            )

    if panel is not None:
        actor_profs = _panel_actor_profiles(panel, memory) if memory is not None else []
        if panel.subject_gender == "male":
            notes.append("SUBJECT GENDER: MALE (preserve masculine features and build from <image1>).")
        elif panel.subject_gender == "female":
            notes.append("SUBJECT GENDER: FEMALE (preserve feminine features and build from <image1>).")
        elif len(actor_profs) == 1:
            prof_g = extract_gender_tag(actor_profs[0].gender_and_pronouns)
            if prof_g == "male":
                notes.append("SUBJECT GENDER: MALE (preserve masculine features and build from <image1>).")
            elif prof_g == "female":
                notes.append("SUBJECT GENDER: FEMALE (preserve feminine features and build from <image1>).")

        if len(actor_profs) == 1 and actor_profs[0].life_stage != "unknown":
            stage_label = actor_profs[0].life_stage.replace("_", " ")
            notes.append(
                f"SUBJECT LIFE STAGE: {stage_label} (match the character's drawn age and proportions in <image1>)."
            )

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


def decide_repair_action(
    audits: list[PanelAudit],
    *,
    split_mode: bool = False,
    has_locked_override: bool = False,
) -> RepairAction:
    """Single authoritative root-cause repair router used by auto QA, Harness, Web, and MCP."""
    if not audits:
        return "needs_review"
    fail_audits = [a for a in audits if a.verdict == "fail"]
    if not fail_audits:
        if any(a.verdict == "uncertain" for a in audits):
            return "needs_review"
        return "none"

    defects = [d for a in fail_audits for d in a.defects]
    if not defects:
        return "needs_review"

    codes = {d.code for d in defects}
    origins = {getattr(d, "origin", "uncertain") for d in defects}

    # Explicit plan hallucination takes highest priority: NEVER reroll a wrong plan!
    if "PLAN_HALLUCINATION" in codes or "plan" in origins:
        return "replan_and_rerender"
    if "memory" in origins:
        return "needs_review" if has_locked_override else "resolve_memory"

    text_codes = {"TEXT_OVERFLOW", "TEXT_MISSING", "TRANSLATION_ERROR"}
    if codes <= text_codes or (origins == {"typeset"}):
        return "cpu_retypeset"
    if codes == {"COMPOSITE_ERROR"} or (origins == {"composite"}):
        return "cpu_recomposite"
    if codes == {"UNCERTAIN"}:
        return "needs_review"

    upstream_codes = {
        "WRONG_CHARACTER",
        "AGE_STAGE_DRIFT",
        "WRONG_ENVIRONMENT",
        "WARDROBE_DRIFT",
    }
    if codes & upstream_codes:
        if has_locked_override and split_mode:
            return "gpu_repair_panel"
        return "needs_review"

    # LAYOUT_ERROR / LAYOUT_DRIFT must NEVER blindly reroll bad geometry!
    if "LAYOUT_ERROR" in codes or "LAYOUT_DRIFT" in codes or "layout" in origins:
        return "needs_review"

    gen_codes = {
        "POSE_OR_PROP_LOSS",
        "STYLE_DRIFT_CARTOON",
        "ANATOMY_DEFECT",
        "EXPOSURE_DARK",
    }
    if "render" in origins or (codes & gen_codes):
        return "gpu_repair_panel" if split_mode else "gpu_reroll_candidates"
    return "needs_review"


def map_audit_to_repair_action(audit: PanelAudit) -> RepairAction:
    """Delegate single-audit routing to the unified ``decide_repair_action`` policy."""
    return decide_repair_action([audit], split_mode=True)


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

    def bump_state(self, page_index: int | None = None) -> None:
        """Invalidate duplicate-call memory AND revoke stale verified eligibility."""
        self.state_version += 1
        self.seen_calls.clear()
        if page_index is None:
            self.verified_pages.clear()
        else:
            self.verified_pages = [p for p in self.verified_pages if int(p) != int(page_index)]

    def record_inspected_output(self, page_index: int) -> None:
        if page_index not in self.inspected_output_pages:
            self.inspected_output_pages.append(page_index)

    def record_verified_page(self, page_index: int) -> None:
        if page_index not in self.verified_pages:
            self.verified_pages.append(page_index)
        self.record_inspected_output(page_index)

    def revoke_verified_page(self, page_index: int) -> None:
        self.verified_pages = [p for p in self.verified_pages if int(p) != int(page_index)]

    def can_finish(
        self,
        claimed_pages: list[int] | None = None,
        *,
        allow_empty_evidence: bool = False,
    ) -> tuple[bool, list[int]]:
        """Derive real verified pages strictly from current audited/verified output state."""
        evidenced = sorted(set(self.verified_pages))
        if self.pending_panels:
            return False, evidenced
        if claimed_pages:
            missing = [int(p) for p in claimed_pages if int(p) not in evidenced]
            if missing:
                return False, [int(p) for p in claimed_pages if int(p) in evidenced]
        if self.target_pages:
            all_covered = all(int(p) in evidenced for p in self.target_pages)
            return all_covered, [p for p in evidenced if p in set(self.target_pages)]
        if not evidenced and not allow_empty_evidence:
            return False, []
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
