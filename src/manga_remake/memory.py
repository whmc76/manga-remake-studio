"""Whole-book understanding memory, chapter isolation, and multi-page rolling context."""

from __future__ import annotations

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

EnvironmentKind = Literal["outdoor", "indoor", "mixed", "unknown"]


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


class PanelDetail(BaseModel):
    """Ground-truth visual breakdown of a single panel on a manga page."""

    panel_index: int = 1
    location: str = ""
    indoor_or_outdoor: EnvironmentKind = "unknown"
    ground_material: str = ""
    lighting: str = ""
    characters_and_outfits: list[str] = Field(default_factory=list)
    action: str = ""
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
    lighting_and_atmosphere: str = ""
    wardrobe_rules: str = ""
    summary: str = ""


class GlossaryEntry(BaseModel):
    """Consistent multilingual terminology entry."""

    source_term: str
    category: Literal["character", "place", "org", "term", "other"] = "term"
    translations: dict[str, str] = Field(default_factory=dict)
    notes: str = ""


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
            lines.append("Chapter Characters (isolated — do NOT borrow from other chapters):")
            for ch in self.characters:
                alias_str = f" (aliases: {', '.join(ch.aliases)})" if ch.aliases else ""
                gender_str = f" [{ch.gender_and_pronouns}]" if ch.gender_and_pronouns else ""
                lines.append(f"- {ch.canonical_name}{alias_str}{gender_str}: {ch.appearance}")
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
    manual_notes: str = ""
    updated_at: float = Field(default_factory=time.time)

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

    seen: set[str] = set()
    kept: list[str] = []
    for raw_tok in negative_prompt.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        low = tok.lower()
        if low in seen:
            continue
        if has_outdoor and any(s in low for s in _OUTDOOR_CONFLICT_SUBSTRS):
            continue
        if has_indoor and any(s in low for s in _INDOOR_CONFLICT_SUBSTRS):
            continue
        seen.add(low)
        kept.append(tok)
    return ", ".join(kept)
