"""Whole-book understanding memory, chapter isolation, and multi-page rolling context."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field

PageRole = Literal[
    "cover",
    "frontispiece",
    "chapter_title",
    "story",
    "credits",
    "extra",
    "blank",
]

NON_STORY_ROLES: frozenset[str] = frozenset(
    {"cover", "frontispiece", "chapter_title", "credits", "extra", "blank"}
)
UNDERSTANDING_VERSION = 1

EnvironmentKind = Literal["outdoor", "indoor", "mixed", "unknown"]
TransitionKind = Literal[
    "start",
    "continuous_action",
    "same_scene_angle_cut",
    "time_skip",
    "hard_scene_cut",
]
SubjectGender = Literal["female", "male", "mixed", "none", "unknown"]
AttributeStatus = Literal["confirmed", "provisional", "unknown", "conflict"]
LifeStage = Literal[
    "child",
    "high_school_student",
    "young_adult",
    "adult",
    "middle_aged",
    "elderly",
    "unknown",
]
DefectCode = Literal[
    "WRONG_CHARACTER",
    "AGE_STAGE_DRIFT",
    "WRONG_ENVIRONMENT",
    "WARDROBE_DRIFT",
    "POSE_OR_PROP_LOSS",
    "TEXT_OVERFLOW",
    "TRANSLATION_ERROR",
    "LAYOUT_ERROR",
    "UNCERTAIN",
]

ALLOWED_CHARACTER_OVERRIDE_FIELDS: frozenset[str] = frozenset(
    {
        "canonical_name",
        "aliases",
        "chapter_ids",
        "gender_and_pronouns",
        "gender_status",
        "life_stage",
        "age_and_life_stage",
        "age_min",
        "age_max",
        "affiliation_or_role",
        "speech_style",
        "appearance",
        "canonical_palette",
        "wardrobe_by_scene",
    }
)


def detect_color_page(
    path: Path,
    chroma_threshold: int = 28,
    ratio_threshold: float = 0.08,
) -> tuple[bool, float]:
    """Detect whether a manga page is a full-color page/cover using pure Pillow.

    Returns ``(is_color_page, colored_pixel_ratio)``.
    """
    with Image.open(path) as im:
        small = im.convert("RGB").resize((96, 96))
        flat_fn = getattr(small, "get_flattened_data", small.getdata)
        pixels = list(flat_fn())
    if not pixels:
        return False, 0.0
    colored = sum(1 for r, g, b in pixels if (max(r, g, b) - min(r, g, b)) > chroma_threshold)
    ratio = colored / float(len(pixels))
    return (ratio > ratio_threshold), round(ratio, 4)


class Evidence(BaseModel):
    """Source-grounded observation or dialogue quote supporting a memory claim."""

    evidence_id: str
    page_index: int
    panel_index: int | None = None
    source: Literal["visual", "dialogue", "manual"] = "visual"
    observation: str = ""
    quote: str = ""


class PersonObservation(BaseModel):
    """Map-stage raw visual observation of a visible figure (no premature identity lock)."""

    observation_id: str
    panel_index: int | None = None
    visible_traits: list[str] = Field(default_factory=list)
    clothing: list[str] = Field(default_factory=list)
    action: str = ""
    identity_hint: str = ""
    gender_hint: Literal["male", "female", "unknown"] = "unknown"
    evidence_ids: list[str] = Field(default_factory=list)


class CharacterOverride(BaseModel):
    """Explicit locked human/director override preserved across Reduce re-runs."""

    char_id: str
    fields: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    locked: bool = True


class PanelActor(BaseModel):
    """ID-grounded cast reference inside one panel."""

    char_id: str | None = None
    resolution: Literal["confirmed", "provisional", "unknown"] = "unknown"
    evidence_ids: list[str] = Field(default_factory=list)


class PanelArtifact(BaseModel):
    """Persisted per-panel render output and cache/audit metadata."""

    panel_index: int
    image_path: str = ""
    image_sha256: str = ""
    input_hash: str = ""
    seed: int = 0
    audit_status: Literal["pending", "passed", "failed", "needs_review"] = "pending"
    repair_count: int = 0


class PanelDefect(BaseModel):
    """Structured defect emitted by post-render visual audit."""

    code: DefectCode = "UNCERTAIN"
    severity: Literal["minor", "major", "critical"] = "major"
    observation: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class PanelAudit(BaseModel):
    """Structured post-render visual critique result for a single panel."""

    panel_index: int
    verdict: Literal["pass", "fail", "uncertain"] = "uncertain"
    defects: list[PanelDefect] = Field(default_factory=list)
    summary: str = ""
    audited_at: float = Field(default_factory=time.time)


class PanelDetail(BaseModel):
    """Ground-truth visual breakdown of a single panel on a manga page."""

    panel_index: int = 1
    scene_id: str | None = None
    actors: list[PanelActor] = Field(default_factory=list)
    location: str = ""
    indoor_or_outdoor: EnvironmentKind = "unknown"
    ground_material: str = ""
    lighting: str = ""
    characters_and_outfits: list[str] = Field(default_factory=list)
    characters_in_panel: list[str] = Field(default_factory=list)
    subject_gender: SubjectGender = "unknown"
    action: str = ""
    scene_group: str = ""
    transition_from_prev: TransitionKind = "start"
    continuity_note: str = ""
    bbox: list[int] = Field(default_factory=list)
    edit_prompt: str = ""


class PageScanNote(BaseModel):
    """Map-stage lightweight scan record for one manga page."""

    page_index: int
    page_role: PageRole = "story"
    chapter_hint: str = ""
    scene_hint: str = ""
    is_scene_transition: bool = False
    dialogue_snippets: list[str] = Field(default_factory=list)
    visible_outfits: list[str] = Field(default_factory=list)
    visible_environment: str = ""
    beat_summary: str = ""
    is_color_page: bool = False
    color_palette_observations: list[str] = Field(default_factory=list)
    person_observations: list[PersonObservation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    scan_level: Literal["legacy", "compact", "deep"] = "legacy"
    scene_segments: list[str] = Field(default_factory=list)
    review_flags: list[str] = Field(default_factory=list)
    source_sha256: str = ""


class ChapterRecord(BaseModel):
    """Story boundary within a book or anthology."""

    chapter_id: str
    title: str
    start_page: int
    end_page: int
    genre_and_tone: str = ""
    summary: str = ""
    setting_summary: str = ""


class CharacterProfile(BaseModel):
    """Chapter-isolated character identity with per-scene wardrobe mapping."""

    char_id: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    chapter_ids: list[str] = Field(default_factory=list)
    gender_and_pronouns: str = ""
    gender_status: AttributeStatus = "unknown"
    life_stage: LifeStage = "unknown"
    age_and_life_stage: str = ""
    age_min: int | None = None
    age_max: int | None = None
    affiliation_or_role: str = ""
    evidence_quotes: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    speech_style: str = ""
    appearance: str = ""  # Physical traits only (hair, face, build), never a fixed outfit.
    canonical_palette: dict[str, str] = Field(default_factory=dict)  # Official colors extracted from color pages.
    wardrobe_by_scene: dict[str, str] = Field(default_factory=dict)


class SceneRecord(BaseModel):
    """Coherent scene span within a chapter."""

    scene_id: str
    chapter_id: str = ""
    start_page: int
    end_page: int
    location: str = ""
    indoor_or_outdoor: EnvironmentKind = "unknown"
    ground_and_props: str = ""
    background_objects: list[str] = Field(default_factory=list)
    lighting_and_atmosphere: str = ""
    wardrobe_rules: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    summary: str = ""


class GlossaryEntry(BaseModel):
    """Consistent multilingual terminology entry."""

    source_term: str
    category: Literal["character", "place", "org", "term", "other"] = "term"
    translations: dict[str, str] = Field(default_factory=dict)
    chapter_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class ReduceWindow(BaseModel):
    """Bounded per-window synthesis output used by hierarchical whole-book Reduce."""

    window_id: str
    core_start: int
    core_end: int
    input_hash: str = ""
    book_title: str = ""
    source_language: str = ""
    is_anthology: bool = False
    chapters: list[ChapterRecord] = Field(default_factory=list)
    scenes: list[SceneRecord] = Field(default_factory=list)
    characters: list[CharacterProfile] = Field(default_factory=list)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    tail_summary: str = ""


class ContextSlice(BaseModel):
    """Scoped context injected into page planning and translation."""

    page_index: int
    page_role: PageRole = "story"
    chapter: ChapterRecord | None = None
    scenes: list[SceneRecord] = Field(default_factory=list)
    characters: list[CharacterProfile] = Field(default_factory=list)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    rolling_prev: list[dict[str, Any]] = Field(default_factory=list)
    lookahead_next: dict[str, Any] | None = None
    manual_notes: str = ""

    def to_prompt_text(self, target_language: str = "") -> str:
        lines: list[str] = []
        if self.chapter:
            lines.append(
                f"Active Chapter: [{self.chapter.chapter_id}] {self.chapter.title} "
                f"(pages {self.chapter.start_page + 1}-{self.chapter.end_page + 1})"
            )
            if self.chapter.genre_and_tone:
                lines.append(f"  Genre/Tone: {self.chapter.genre_and_tone}")
            if self.chapter.setting_summary:
                lines.append(f"  Setting: {self.chapter.setting_summary}")

        if self.scenes:
            lines.append("Active Scene(s) Overlapping This Page:")
            for sc in self.scenes:
                lines.append(
                    f"- [{sc.scene_id}] {sc.location} ({sc.indoor_or_outdoor}, "
                    f"pages {sc.start_page + 1}-{sc.end_page + 1})"
                )
                if sc.ground_and_props:
                    lines.append(f"  Ground/Props: {sc.ground_and_props}")
                if sc.lighting_and_atmosphere:
                    lines.append(f"  Lighting: {sc.lighting_and_atmosphere}")
                if sc.wardrobe_rules:
                    lines.append(f"  Wardrobe Rules: {sc.wardrobe_rules}")

        if self.characters:
            lines.append("Chapter Characters (isolated — use exact [char_id] in panel actors[]):")
            for ch in self.characters:
                alias_str = f" (aliases: {', '.join(ch.aliases)})" if ch.aliases else ""
                gender_str = f" [{ch.gender_and_pronouns}; status={ch.gender_status}]" if ch.gender_and_pronouns else f" [gender_status={ch.gender_status}]"
                lines.append(f"- [char_id={ch.char_id}] {ch.canonical_name}{alias_str}{gender_str}: {ch.appearance}")
                if ch.life_stage != "unknown":
                    lines.append(f"  LifeStage: {ch.life_stage}")
                if ch.age_and_life_stage:
                    lines.append(f"  Age/Stage (STRICT): {ch.age_and_life_stage}")
                if ch.affiliation_or_role:
                    lines.append(f"  Affiliation/Role: {ch.affiliation_or_role}")
                if ch.evidence_quotes:
                    lines.append(f"  Evidence: {' / '.join(ch.evidence_quotes[:4])}")
                if ch.speech_style:
                    lines.append(f"  Speech style: {ch.speech_style}")
                if ch.canonical_palette:
                    pal_pairs = "; ".join(f"{k}={v}" for k, v in ch.canonical_palette.items() if v)
                    if pal_pairs:
                        lines.append(
                            "  Official Color Palette (from book color pages — apply ONLY to garments "
                            "actually drawn on this page; NEVER default to monochrome 'grey' when an "
                            f"official color is known, and NEVER import outfits/bib numbers from another story): {pal_pairs}"
                        )
                for sid, outfit in ch.wardrobe_by_scene.items():
                    lines.append(f"  Wardrobe in [{sid}]: {outfit}")

        if self.glossary:
            g_lines: list[str] = []
            for entry in self.glossary:
                if target_language and target_language != "keep_original":
                    tr = entry.translations.get(target_language)
                    if tr:
                        g_lines.append(f"- {entry.source_term} => {tr} ({entry.category})")
                        continue
                if entry.translations:
                    pairs = ", ".join(f"{k}:{v}" for k, v in entry.translations.items() if v)
                    if pairs:
                        g_lines.append(f"- {entry.source_term} => {pairs}")
            if g_lines:
                lines.append("Terminology Glossary (MUST keep consistent):")
                lines.extend(g_lines)

        if self.rolling_prev:
            lines.append("Recent Previous Pages (rolling memory):")
            for prev in self.rolling_prev:
                pno = int(prev["page_index"]) + 1
                sid = prev.get("scene_id") or ""
                summary = prev.get("summary") or ""
                lines.append(f"- Page {pno}{f' [{sid}]' if sid else ''}: {summary}")
                cdec = prev.get("color_decisions") or {}
                if cdec:
                    locked = "; ".join(f"{k}={v}" for k, v in list(cdec.items())[:8])
                    lines.append(f"  Locked colors: {locked}")
                dlg = prev.get("dialogue") or []
                if dlg:
                    lines.append(f"  Dialogue: {' / '.join(str(x) for x in dlg[:6])}")

        if self.lookahead_next:
            nxt = self.lookahead_next
            pno = int(nxt["page_index"]) + 1
            trans = " [SCENE TRANSITION]" if nxt.get("is_scene_transition") else ""
            lines.append(f"Next Page Lookahead (Page {pno}{trans}):")
            if nxt.get("beat_summary"):
                lines.append(f"  Summary: {nxt['beat_summary']}")
            if nxt.get("visible_environment"):
                lines.append(f"  Environment: {nxt['visible_environment']}")
            if nxt.get("visible_outfits"):
                lines.append(f"  Outfits: {'; '.join(nxt['visible_outfits'][:4])}")

        if self.manual_notes.strip():
            lines.append(f"User Override Notes:\n{self.manual_notes.strip()}")

        return "\n".join(lines).strip()


class BookMemory(BaseModel):
    """Authoritative Map-Reduce whole-book understanding store."""

    book_title: str = ""
    source_language: str = ""
    is_anthology: bool = False
    content_rating: Literal["unknown", "all_ages", "mature_ecchi", "adult_r18"] = "unknown"
    color_reference_pages: list[int] = Field(default_factory=list)
    scanned_pages: list[int] = Field(default_factory=list)
    page_notes: list[PageScanNote] = Field(default_factory=list)
    chapters: list[ChapterRecord] = Field(default_factory=list)
    characters: list[CharacterProfile] = Field(default_factory=list)
    scenes: list[SceneRecord] = Field(default_factory=list)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    character_overrides: list[CharacterOverride] = Field(default_factory=list)
    manual_notes: str = ""
    understanding_complete: bool = False
    understanding_version: int = 0
    source_fingerprint: str = ""
    understanding_revision: str = ""
    deep_scanned_pages: list[int] = Field(default_factory=list)
    updated_at: float = Field(default_factory=time.time)

    def is_understood(self, total_pages: int, source_fingerprint: str) -> bool:
        """Return True only when every page of the current source has been completely understood."""
        if total_pages <= 0:
            return False
        indices = [n.page_index for n in self.page_notes]
        expected = list(range(total_pages))
        return (
            self.understanding_complete
            and self.understanding_version == UNDERSTANDING_VERSION
            and (not source_fingerprint or self.source_fingerprint == source_fingerprint)
            and len(indices) == total_pages
            and set(indices) == set(expected)
            and self.scanned_pages == expected
        )

    def character_by_id(self, char_id: str) -> CharacterProfile | None:
        cid = (char_id or "").strip()
        if not cid:
            return None
        for ch in self.characters:
            if ch.char_id == cid:
                return ch
        return None

    def scene_by_id(self, scene_id: str) -> SceneRecord | None:
        sid = (scene_id or "").strip()
        if not sid:
            return None
        for sc in self.scenes:
            if sc.scene_id == sid:
                return sc
        return None

    def apply_overrides(self) -> list[str]:
        """Re-apply locked CharacterOverrides after Reduce; report any unresolved char_ids."""
        unresolved: list[str] = []
        for ov in self.character_overrides:
            if not ov.locked:
                continue
            profile = self.character_by_id(ov.char_id)
            if profile is None:
                unresolved.append(ov.char_id)
                continue
            for key, value in ov.fields.items():
                if key not in ALLOWED_CHARACTER_OVERRIDE_FIELDS:
                    continue
                if isinstance(value, dict) and isinstance(getattr(profile, key, None), dict):
                    merged = dict(getattr(profile, key))
                    merged.update(value)
                    setattr(profile, key, merged)
                else:
                    setattr(profile, key, value)
        return unresolved

    def note_for_page(self, page_index: int) -> PageScanNote | None:
        for n in self.page_notes:
            if n.page_index == page_index:
                return n
        return None

    def upsert_page_notes(self, notes: list[PageScanNote]) -> None:
        by_idx = {n.page_index: n for n in self.page_notes}
        for n in notes:
            by_idx[n.page_index] = n
        self.page_notes = [by_idx[k] for k in sorted(by_idx)]
        self.scanned_pages = sorted(by_idx)
        self.updated_at = time.time()

    def chapter_for_page(self, page_index: int) -> ChapterRecord | None:
        for ch in self.chapters:
            if ch.start_page <= page_index <= ch.end_page:
                return ch
        return None

    def scenes_for_page(self, page_index: int) -> list[SceneRecord]:
        return [sc for sc in self.scenes if sc.start_page <= page_index <= sc.end_page]

    def characters_for_chapter(self, chapter_id: str) -> list[CharacterProfile]:
        """Strictly return characters assigned to the requested chapter_id."""
        if not chapter_id:
            return []
        return [c for c in self.characters if chapter_id in c.chapter_ids]

    def glossary_text(self, target_language: str = "") -> str:
        lines: list[str] = []
        for entry in self.glossary:
            if target_language and target_language != "keep_original":
                tr = entry.translations.get(target_language)
                if tr:
                    lines.append(f"{entry.source_term} -> {tr}")
                    continue
            if entry.translations:
                pairs = ", ".join(f"{k}:{v}" for k, v in entry.translations.items() if v)
                if pairs:
                    lines.append(f"{entry.source_term} -> {pairs}")
        return "\n".join(lines)

    def build_context_slice(
        self,
        page_index: int,
        pages: list[Any],
        window: int = 3,
    ) -> ContextSlice:
        """Build a chapter-isolated, multi-page rolling context slice for page_index."""
        page_note = self.note_for_page(page_index)
        page_role: PageRole = page_note.page_role if page_note else "story"

        # Non-story pages (covers, frontispieces, credits) must not inherit story scenes.
        if page_role in NON_STORY_ROLES:
            return ContextSlice(
                page_index=page_index,
                page_role=page_role,
                glossary=list(self.glossary),
                manual_notes=self.manual_notes,
            )

        chapter = self.chapter_for_page(page_index)
        active_scenes = [
            sc
            for sc in self.scenes_for_page(page_index)
            if (not chapter or not sc.chapter_id or sc.chapter_id == chapter.chapter_id)
        ]
        active_scene_ids = {sc.scene_id for sc in active_scenes}

        # Include previous page's scene_id if recorded so transitions stay grounded.
        prev_rec = pages[page_index - 1] if 0 <= page_index - 1 < len(pages) else None
        if prev_rec is not None:
            prev_role = getattr(prev_rec, "page_role", "") or (
                self.note_for_page(page_index - 1).page_role
                if self.note_for_page(page_index - 1)
                else ""
            )
            prev_ch = self.chapter_for_page(page_index - 1)
            same_ch = (not chapter) or (not prev_ch) or (prev_ch.chapter_id == chapter.chapter_id)
            if same_ch and prev_role not in NON_STORY_ROLES:
                prev_sid = getattr(prev_rec, "scene_id", "")
                if prev_sid:
                    active_scene_ids.add(prev_sid)

        cur_rec = pages[page_index] if 0 <= page_index < len(pages) else None
        if cur_rec is not None and getattr(cur_rec, "scene_id", ""):
            active_scene_ids.add(getattr(cur_rec, "scene_id"))

        # Strict chapter isolation for characters and scene-scoped wardrobes.
        filtered_chars: list[CharacterProfile] = []
        raw_chars = self.characters_for_chapter(chapter.chapter_id) if chapter else []
        for ch in raw_chars:
            if active_scene_ids:
                scoped_wardrobe = {
                    sid: outfit
                    for sid, outfit in ch.wardrobe_by_scene.items()
                    if sid in active_scene_ids
                }
            else:
                scoped_wardrobe = dict(ch.wardrobe_by_scene)
            filtered_chars.append(ch.model_copy(update={"wardrobe_by_scene": scoped_wardrobe}))

        # Rolling memory from up to `window` previous story pages in the same chapter.
        rolling_prev: list[dict[str, Any]] = []
        if window > 0:
            collected: list[dict[str, Any]] = []
            for p_idx in range(page_index - 1, -1, -1):
                if len(collected) >= window:
                    break
                p_note = self.note_for_page(p_idx)
                p_rec = pages[p_idx] if 0 <= p_idx < len(pages) else None
                p_role = (
                    p_note.page_role
                    if p_note
                    else (getattr(p_rec, "page_role", "") or "story")
                )
                if p_role in NON_STORY_ROLES:
                    continue
                p_ch = self.chapter_for_page(p_idx)
                if chapter and p_ch and p_ch.chapter_id != chapter.chapter_id:
                    continue
                summary = (
                    (getattr(p_rec, "scene_summary", "") if p_rec else "")
                    or (p_note.beat_summary if p_note else "")
                )
                dialogue = (
                    (list(getattr(p_rec, "dialogue_read", []) or []) if p_rec else [])
                    or (list(p_note.dialogue_snippets) if p_note else [])
                )
                color_decisions = (
                    dict(getattr(p_rec, "color_decisions", {}) or {}) if p_rec else {}
                )
                scene_id = (
                    (getattr(p_rec, "scene_id", "") if p_rec else "")
                    or (p_note.scene_hint if p_note else "")
                )
                if summary or dialogue or color_decisions:
                    collected.append(
                        {
                            "page_index": p_idx,
                            "scene_id": scene_id,
                            "summary": summary,
                            "dialogue": dialogue,
                            "color_decisions": color_decisions,
                        }
                    )
            rolling_prev = list(reversed(collected))

        # Lookahead for N+1 page if same chapter and available.
        lookahead_next: dict[str, Any] | None = None
        next_idx = page_index + 1
        if next_idx < len(pages):
            n_ch = self.chapter_for_page(next_idx)
            same_ch = (not chapter) or (not n_ch) or (n_ch.chapter_id == chapter.chapter_id)
            n_note = self.note_for_page(next_idx)
            if same_ch and n_note and n_note.page_role not in NON_STORY_ROLES:
                lookahead_next = {
                    "page_index": next_idx,
                    "page_role": n_note.page_role,
                    "is_scene_transition": n_note.is_scene_transition,
                    "visible_environment": n_note.visible_environment,
                    "visible_outfits": list(n_note.visible_outfits),
                    "beat_summary": n_note.beat_summary,
                    "dialogue_snippets": list(n_note.dialogue_snippets),
                }

        return ContextSlice(
            page_index=page_index,
            page_role=page_role,
            chapter=chapter,
            scenes=active_scenes,
            characters=filtered_chars,
            glossary=list(self.glossary),
            rolling_prev=rolling_prev,
            lookahead_next=lookahead_next,
            manual_notes=self.manual_notes,
        )


_OUTDOOR_CONFLICT_SUBSTRS = (
    "outdoor",
    "daylight",
    "sunlight",
    "sunlit",
    "beach",
    "sand",
)
_INDOOR_CONFLICT_SUBSTRS = (
    "indoor",
    "interior",
    "office",
    "classroom",
    "room",
)


def sanitize_negative_prompt(
    negative_prompt: str,
    panel_breakdown: list[PanelDetail],
    page_role: str = "story",
) -> str:
    """Deduplicate negative prompt tokens and remove tokens contradicting visible panels."""
    has_outdoor = any(p.indoor_or_outdoor in ("outdoor", "mixed") for p in panel_breakdown)
    has_indoor = any(p.indoor_or_outdoor in ("indoor", "mixed") for p in panel_breakdown)
    panel_blob = " ".join(
        f"{p.action} {' '.join(p.characters_and_outfits)}"
        for p in panel_breakdown
    ).lower()
    positive_blob = re.sub(
        r"\b(?:no|not|never|without|erase|erasing|remove|removing|free of)\b[^,.;\n]{0,40}",
        " ",
        panel_blob,
    )

    # Keep SFX-artifact bans unless a panel legitimately depicts that object/marking.
    conditional_guards = {
        "tattoo": ("tattoo", "inked skin"),
        "scissors": ("scissor", "shear"),
        "logo": ("logo", "brand print", "jersey number", "bib"),
        "emblem": ("emblem", "crest", "badge", "patch"),
    }
    dark_scene_blob = " ".join(
        f"{p.location} {p.lighting}" for p in panel_breakdown
    ).lower()
    is_explicit_night = bool(
        re.search(
            r"\b(?:night street|night exterior|outdoor.{0,20}night|at night|nighttime|midnight|blackout|pitch dark|lights (?:turned )?off|power out)\b",
            dark_scene_blob,
        )
    )
    night_conflict_substrs = ("pitch dark room", "lights off", "underexposed")

    seen: set[str] = set()
    kept: list[str] = []
    for raw_tok in negative_prompt.split(","):
        tok = re.sub(r"^(?:no|without)\s+", "", raw_tok.strip(), flags=re.IGNORECASE).strip()
        if not tok:
            continue
        low = tok.lower()
        if low in seen:
            continue
        if has_outdoor and any(s in low for s in _OUTDOOR_CONFLICT_SUBSTRS):
            continue
        if has_indoor and any(s in low for s in _INDOOR_CONFLICT_SUBSTRS):
            continue
        if is_explicit_night and any(s in low for s in night_conflict_substrs):
            continue
        if any(
            guard_key in low and any(w in positive_blob for w in allowed_words)
            for guard_key, allowed_words in conditional_guards.items()
        ):
            continue
        seen.add(low)
        kept.append(tok)
    return ", ".join(kept)


_MALE_PANEL_ANTI_FEM_TOKENS = (
    "woman",
    "girl",
    "female face",
    "feminine features",
    "breasts",
    "cleavage",
    "feminine makeup",
    "lipstick",
)


def apply_panel_gender_negatives(base_neg: str, panel: PanelDetail | None) -> str:
    """Enforce anti-feminization negatives on solo-male panels and fix female anti-aging tokens."""
    if panel is None or panel.subject_gender != "male":
        return base_neg

    replacements = {
        "middle-aged woman": "middle-aged man",
        "30s woman": "older man",
    }
    seen: set[str] = set()
    kept: list[str] = []
    for raw_tok in base_neg.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        low = tok.lower()
        if low in replacements:
            tok = replacements[low]
            low = tok.lower()
        if low in seen:
            continue
        seen.add(low)
        kept.append(tok)

    for tok in _MALE_PANEL_ANTI_FEM_TOKENS:
        if tok not in seen:
            seen.add(tok)
            kept.append(tok)
    return ", ".join(kept)


_LIFE_STAGE_PRIORITY: dict[str, int] = {
    "unknown": 0,
    "adult": 1,
    "young_adult": 2,
    "child": 3,
    "high_school_student": 4,
    "middle_aged": 4,
    "elderly": 4,
}
_CHAPTER_BREAK_ROLES: frozenset[str] = frozenset({"cover", "chapter_title"})


def _norm_key(text: str) -> str:
    return re.sub(r"[\s\-_/\\:：·•、,，。()（）\[\]【】]+", "", (text or "").strip().lower())


def _dedup_list(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        clean = str(item or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def merge_reduce_windows(
    windows: list[ReduceWindow],
    page_notes: list[PageScanNote],
    manual_notes: str = "",
) -> BookMemory:
    """Deterministically merge bounded ReduceWindows into one chapter-isolated BookMemory."""
    sorted_wins = sorted(windows, key=lambda w: (w.core_start, w.core_end))
    sorted_notes = sorted(page_notes, key=lambda n: n.page_index)
    notes_by_idx = {n.page_index: n for n in sorted_notes}

    def _has_chapter_break(start_excl: int, end_excl: int) -> bool:
        for p in range(start_excl + 1, end_excl):
            note = notes_by_idx.get(p)
            if note and note.page_role in _CHAPTER_BREAK_ROLES:
                return True
        return False

    # 1. Merge adjacent chapters ONLY when normalized titles match and no cover/title break lies between.
    merged_chapters: list[ChapterRecord] = []
    ch_remap: dict[tuple[str, str], str] = {}
    for w in sorted_wins:
        for c in sorted(w.chapters, key=lambda x: (x.start_page, x.end_page)):
            title_k = _norm_key(c.title)
            matched: ChapterRecord | None = None
            if merged_chapters:
                prev = merged_chapters[-1]
                prev_k = _norm_key(prev.title)
                close_enough = c.start_page <= prev.end_page + 2
                no_break = not _has_chapter_break(prev.end_page, c.start_page)
                if title_k and title_k == prev_k and close_enough and no_break:
                    matched = prev
            if matched is not None:
                matched.end_page = max(matched.end_page, c.end_page)
                matched.start_page = min(matched.start_page, c.start_page)
                if not matched.genre_and_tone and c.genre_and_tone:
                    matched.genre_and_tone = c.genre_and_tone
                if c.summary and c.summary not in matched.summary:
                    matched.summary = f"{matched.summary}; {c.summary}".strip("; ")[:240]
                if not matched.setting_summary and c.setting_summary:
                    matched.setting_summary = c.setting_summary
                ch_remap[(w.window_id, c.chapter_id)] = matched.chapter_id
            else:
                new_id = f"ch{len(merged_chapters) + 1}"
                merged_chapters.append(
                    c.model_copy(update={"chapter_id": new_id})
                )
                ch_remap[(w.window_id, c.chapter_id)] = new_id

    def _map_ch(win_id: str, old_cid: str) -> str:
        if (win_id, old_cid) in ch_remap:
            return ch_remap[(win_id, old_cid)]
        return old_cid

    # 2. Merge contiguous scenes inside the same mapped chapter & normalized location (keeping intra-page dual scenes!).
    merged_scenes: list[SceneRecord] = []
    scene_remap: dict[tuple[str, str], str] = {}
    for w in sorted_wins:
        for sc in sorted(w.scenes, key=lambda x: (x.start_page, x.end_page)):
            mapped_cid = _map_ch(w.window_id, sc.chapter_id)
            loc_k = _norm_key(sc.location)
            matched_sc: SceneRecord | None = None
            for prev in reversed(merged_scenes):
                if prev.chapter_id != mapped_cid:
                    continue
                if prev.indoor_or_outdoor != sc.indoor_or_outdoor:
                    continue
                if not loc_k or _norm_key(prev.location) != loc_k:
                    continue
                if sc.start_page <= prev.end_page + 1:
                    matched_sc = prev
                    break
            if matched_sc is not None:
                matched_sc.start_page = min(matched_sc.start_page, sc.start_page)
                matched_sc.end_page = max(matched_sc.end_page, sc.end_page)
                if not matched_sc.ground_and_props and sc.ground_and_props:
                    matched_sc.ground_and_props = sc.ground_and_props
                if not matched_sc.lighting_and_atmosphere and sc.lighting_and_atmosphere:
                    matched_sc.lighting_and_atmosphere = sc.lighting_and_atmosphere
                if not matched_sc.wardrobe_rules and sc.wardrobe_rules:
                    matched_sc.wardrobe_rules = sc.wardrobe_rules
                matched_sc.background_objects = _dedup_list(
                    [*matched_sc.background_objects, *sc.background_objects]
                )
                matched_sc.evidence_ids = _dedup_list(
                    [*matched_sc.evidence_ids, *sc.evidence_ids]
                )
                if sc.summary and sc.summary not in matched_sc.summary:
                    matched_sc.summary = f"{matched_sc.summary}; {sc.summary}".strip("; ")[:240]
                scene_remap[(w.window_id, sc.scene_id)] = matched_sc.scene_id
            else:
                slug = re.sub(r"[^\w]+", "_", (sc.location or "scene").lower()).strip("_")[:24] or "scene"
                new_sid = f"{mapped_cid or 'bk'}_s{len(merged_scenes) + 1}_{slug}"
                merged_scenes.append(
                    sc.model_copy(
                        update={
                            "scene_id": new_sid,
                            "chapter_id": mapped_cid,
                        }
                    )
                )
                scene_remap[(w.window_id, sc.scene_id)] = new_sid

    # 3. Merge characters STRICTLY within the same mapped chapter (zero cross-chapter leakage!).
    merged_chars: list[CharacterProfile] = []
    for w in sorted_wins:
        for ch in w.characters:
            mapped_cids = _dedup_list([_map_ch(w.window_id, cid) for cid in ch.chapter_ids])
            primary_cid = mapped_cids[0] if mapped_cids else ""
            ch_names = {
                _norm_key(x)
                for x in (ch.char_id, ch.canonical_name, *ch.aliases)
                if _norm_key(x)
            }
            matched_prof: CharacterProfile | None = None
            for existing in merged_chars:
                if primary_cid and primary_cid not in existing.chapter_ids:
                    continue
                if not primary_cid and existing.chapter_ids:
                    continue
                ex_names = {
                    _norm_key(x)
                    for x in (existing.char_id, existing.canonical_name, *existing.aliases)
                    if _norm_key(x)
                }
                if ch_names and (ch_names & ex_names):
                    matched_prof = existing
                    break

            remapped_wardrobe: dict[str, str] = {}
            for old_sid, outfit in ch.wardrobe_by_scene.items():
                new_sid = scene_remap.get((w.window_id, old_sid), old_sid)
                remapped_wardrobe[new_sid] = outfit

            if matched_prof is not None:
                matched_prof.aliases = _dedup_list(
                    [*matched_prof.aliases, ch.canonical_name, *ch.aliases]
                )
                matched_prof.chapter_ids = _dedup_list([*matched_prof.chapter_ids, *mapped_cids])
                matched_prof.evidence_quotes = _dedup_list(
                    [*matched_prof.evidence_quotes, *ch.evidence_quotes]
                )[:12]
                matched_prof.evidence_ids = _dedup_list(
                    [*matched_prof.evidence_ids, *ch.evidence_ids]
                )[:16]
                # Gender conflict detection: never overwrite conflicting confirmed genders silently.
                g_ex = matched_prof.gender_and_pronouns.lower()
                g_new = ch.gender_and_pronouns.lower()
                ex_f = "female" in g_ex or "女" in g_ex
                ex_m = ("male" in g_ex and "female" not in g_ex.replace("male", "")) or "男" in g_ex
                nw_f = "female" in g_new or "女" in g_new
                nw_m = ("male" in g_new and "female" not in g_new.replace("male", "")) or "男" in g_new
                if (ex_f and nw_m) or (ex_m and nw_f):
                    matched_prof.gender_status = "conflict"
                elif not matched_prof.gender_and_pronouns and ch.gender_and_pronouns:
                    matched_prof.gender_and_pronouns = ch.gender_and_pronouns
                    matched_prof.gender_status = ch.gender_status
                elif matched_prof.gender_status != "confirmed" and ch.gender_status == "confirmed":
                    matched_prof.gender_and_pronouns = ch.gender_and_pronouns
                    matched_prof.gender_status = "confirmed"

                if _LIFE_STAGE_PRIORITY.get(ch.life_stage, 0) > _LIFE_STAGE_PRIORITY.get(matched_prof.life_stage, 0):
                    matched_prof.life_stage = ch.life_stage
                if not matched_prof.age_and_life_stage and ch.age_and_life_stage:
                    matched_prof.age_and_life_stage = ch.age_and_life_stage
                if matched_prof.age_min is None and ch.age_min is not None:
                    matched_prof.age_min = ch.age_min
                if matched_prof.age_max is None and ch.age_max is not None:
                    matched_prof.age_max = ch.age_max
                if not matched_prof.affiliation_or_role and ch.affiliation_or_role:
                    matched_prof.affiliation_or_role = ch.affiliation_or_role
                if not matched_prof.speech_style and ch.speech_style:
                    matched_prof.speech_style = ch.speech_style
                if len(ch.appearance) > len(matched_prof.appearance):
                    matched_prof.appearance = ch.appearance
                for k, v in ch.canonical_palette.items():
                    if k not in matched_prof.canonical_palette and v:
                        matched_prof.canonical_palette[k] = v
                for sid, outfit in remapped_wardrobe.items():
                    if sid not in matched_prof.wardrobe_by_scene and outfit:
                        matched_prof.wardrobe_by_scene[sid] = outfit
            else:
                base_cid = re.sub(r"[^\w\-]+", "_", ch.char_id.lower()).strip("_") or f"char_{len(merged_chars) + 1}"
                # Disambiguate colliding char_ids across separate anthology chapters.
                existing_ids = {p.char_id for p in merged_chars}
                final_cid = base_cid if base_cid not in existing_ids else f"{primary_cid}_{base_cid}"
                if final_cid in existing_ids:
                    final_cid = f"{final_cid}_{len(merged_chars) + 1}"
                merged_chars.append(
                    ch.model_copy(
                        update={
                            "char_id": final_cid,
                            "chapter_ids": mapped_cids,
                            "wardrobe_by_scene": remapped_wardrobe,
                        }
                    )
                )

    # 4. Merge glossary entries keyed by (normalized term, chapter_ids tuple).
    glossary_map: dict[tuple[str, tuple[str, ...]], GlossaryEntry] = {}
    for w in sorted_wins:
        for g in w.glossary:
            mapped_g_cids = tuple(sorted(_dedup_list([_map_ch(w.window_id, cid) for cid in g.chapter_ids])))
            key = (_norm_key(g.source_term), mapped_g_cids)
            if not key[0]:
                continue
            existing_g = glossary_map.get(key)
            if existing_g is not None:
                existing_g.translations.update(g.translations)
                if not existing_g.notes and g.notes:
                    existing_g.notes = g.notes
            else:
                glossary_map[key] = g.model_copy(update={"chapter_ids": list(mapped_g_cids)})

    book_title = next((w.book_title for w in sorted_wins if w.book_title.strip()), "")
    source_lang = next((w.source_language for w in sorted_wins if w.source_language.strip()), "")
    is_anthology = len(merged_chapters) > 1 or any(w.is_anthology for w in sorted_wins)

    return BookMemory(
        book_title=book_title,
        source_language=source_lang,
        is_anthology=is_anthology,
        scanned_pages=[n.page_index for n in sorted_notes],
        page_notes=sorted_notes,
        chapters=merged_chapters,
        characters=merged_chars,
        scenes=merged_scenes,
        glossary=list(glossary_map.values()),
        manual_notes=manual_notes,
        deep_scanned_pages=[n.page_index for n in sorted_notes if n.scan_level == "deep"],
    )


def validate_understanding(memory: BookMemory, total_pages: int) -> list[str]:
    """Validate structural integrity of a whole-book BookMemory before publication."""
    errors: list[str] = []
    if total_pages <= 0:
        errors.append("total_pages must be positive")
        return errors
    note_indices = [n.page_index for n in memory.page_notes]
    if len(note_indices) != total_pages or set(note_indices) != set(range(total_pages)):
        errors.append(f"page_notes coverage incomplete: {len(set(note_indices))}/{total_pages}")
    has_story = any(n.page_role not in NON_STORY_ROLES for n in memory.page_notes)
    if has_story and not memory.chapters:
        errors.append("story pages present but no chapters extracted")
    for ch in memory.chapters:
        if ch.start_page < 0 or ch.end_page >= total_pages or ch.start_page > ch.end_page:
            errors.append(f"invalid chapter bounds for {ch.chapter_id}: [{ch.start_page}, {ch.end_page}]")
    for sc in memory.scenes:
        if sc.start_page < 0 or sc.end_page >= total_pages or sc.start_page > sc.end_page:
            errors.append(f"invalid scene bounds for {sc.scene_id}: [{sc.start_page}, {sc.end_page}]")
    return errors
