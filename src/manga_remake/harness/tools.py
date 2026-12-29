"""Typed tool registry and single-source-of-truth manga remaking tools."""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from ..memory import GlossaryEntry
from ..pipeline import MangaPipeline, parse_page_range
from ..translator import BubbleItem


class ToolResult(BaseModel):
    """Structured observation returned by a tool call."""

    ok: bool = True
    summary: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    image_paths: list[str] = Field(default_factory=list)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Minimal registry exporting OpenAI tool schemas and safe execution."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def openai_schemas(self, allowed: set[str] | None = None) -> list[dict[str, Any]]:
        return [
            spec.openai_schema()
            for name, spec in self._tools.items()
            if allowed is None or name in allowed
        ]

    async def call(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        allowed: set[str] | None = None,
    ) -> ToolResult:
        if allowed is not None and name not in allowed:
            return ToolResult(
                ok=False,
                summary=f"Tool '{name}' is not allowed in the current director phase. Allowed: {', '.join(sorted(allowed))}",
            )
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(
                ok=False,
                summary=f"Unknown tool '{name}'. Available: {', '.join(self.names())}",
            )
        if arguments is not None and not isinstance(arguments, dict):
            return ToolResult(
                ok=False,
                summary=f"Tool '{name}' arguments must be a JSON object.",
            )
        kwargs = arguments if isinstance(arguments, dict) else {}
        required_keys = list((spec.parameters or {}).get("required") or [])
        missing = [k for k in required_keys if k not in kwargs or kwargs[k] is None]
        if missing:
            return ToolResult(
                ok=False,
                summary=f"Tool '{name}' missing required argument(s): {', '.join(missing)}",
            )
        try:
            res = spec.handler(**kwargs)
            if inspect.isawaitable(res):
                res = await res
            if isinstance(res, ToolResult):
                return res
            if isinstance(res, dict):
                return ToolResult(ok=True, summary="ok", data=res)
            return ToolResult(ok=True, summary=str(res))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Tool '{name}' failed: {exc}")


def build_manga_tools(
    pipeline: MangaPipeline,
    cancel_event: asyncio.Event | None = None,
) -> ToolRegistry:
    """Create the 12 focused tools wrapping the authoritative MangaPipeline & BookMemory."""
    reg = ToolRegistry()
    m = pipeline.manifest

    def _check_idx(page_index: int) -> int:
        idx = int(page_index)
        if not (0 <= idx < len(m.pages)):
            raise ValueError(f"page_index {idx} out of range [0..{len(m.pages) - 1}]")
        return idx

    def _get_project_overview() -> ToolResult:
        planned = sum(1 for p in m.pages if p.edit_prompt.strip())
        clean_done = sum(
            1 for p in m.pages if p.clean_output_path and Path(p.clean_output_path).exists()
        )
        translated = sum(1 for p in m.pages if p.bubbles)
        bm = m.book_memory
        data = {
            "name": m.name,
            "total_pages": len(m.pages),
            "style_preset": m.style_preset,
            "target_language": m.target_language,
            "text_mode": m.text_mode.value,
            "use_scene_anchor_ref": m.use_scene_anchor_ref,
            "color_reference_pages": list(bm.color_reference_pages),
            "scanned_pages_count": len(bm.scanned_pages),
            "chapters_count": len(bm.chapters),
            "scenes_count": len(bm.scenes),
            "characters_count": len(bm.characters),
            "glossary_count": len(bm.glossary),
            "planned_pages_count": planned,
            "translated_pages_count": translated,
            "clean_rendered_count": clean_done,
        }
        return ToolResult(
            ok=True,
            summary=(
                f"Project '{m.name}': {len(m.pages)} pages, style={m.style_preset}, "
                f"lang={m.target_language}, mode={m.text_mode.value}, "
                f"memory(ch={len(bm.chapters)}, sc={len(bm.scenes)}, char={len(bm.characters)}, gl={len(bm.glossary)}), "
                f"planned={planned}, translated={translated}, clean={clean_done}."
            ),
            data=data,
        )

    def _query_book_memory(section: str = "summary", page_index: int | None = None) -> ToolResult:
        bm = m.book_memory
        sec = section.strip().lower()
        if sec == "chapters":
            return ToolResult(
                summary=f"{len(bm.chapters)} chapter(s)",
                data={"chapters": [c.model_dump() for c in bm.chapters]},
            )
        if sec == "characters":
            return ToolResult(
                summary=f"{len(bm.characters)} character(s)",
                data={"characters": [c.model_dump() for c in bm.characters]},
            )
        if sec == "scenes":
            return ToolResult(
                summary=f"{len(bm.scenes)} scene(s)",
                data={"scenes": [s.model_dump() for s in bm.scenes]},
            )
        if sec == "glossary":
            return ToolResult(
                summary=f"{len(bm.glossary)} glossary entry(ies)",
                data={"glossary": [g.model_dump() for g in bm.glossary]},
            )
        if sec == "context_slice":
            if page_index is None:
                return ToolResult(ok=False, summary="page_index is required for section='context_slice'")
            idx = _check_idx(page_index)
            sl = bm.build_context_slice(idx, m.pages, window=pipeline.config.context_window)
            return ToolResult(
                summary=f"Context slice for page_index={idx} (role={sl.page_role})",
                data={
                    "page_index": idx,
                    "page_role": sl.page_role,
                    "context_text": sl.to_prompt_text(m.target_language),
                },
            )
        # Default summary
        return ToolResult(
            summary=f"BookMemory summary: title='{bm.book_title}', scanned={len(bm.scanned_pages)} pages",
            data={
                "book_title": bm.book_title,
                "source_language": bm.source_language,
                "is_anthology": bm.is_anthology,
                "scanned_pages": bm.scanned_pages[:40],
                "chapters": [{"id": c.chapter_id, "title": c.title, "range": [c.start_page, c.end_page]} for c in bm.chapters],
                "scenes": [{"id": s.scene_id, "env": s.indoor_or_outdoor, "range": [s.start_page, s.end_page], "location": s.location} for s in bm.scenes],
                "characters": [{"id": c.char_id, "name": c.canonical_name, "chapters": c.chapter_ids} for c in bm.characters],
                "glossary_count": len(bm.glossary),
                "manual_notes": bm.manual_notes,
            },
        )

    async def _scan_book_pages(page_range: str, force: bool = False) -> ToolResult:
        indices = parse_page_range(page_range, len(m.pages))
        if not indices:
            return ToolResult(ok=False, summary=f"No pages matched range '{page_range}'.")
        memory = await pipeline.understand_book(indices, cancel_event=cancel_event, force=force)
        return ToolResult(
            ok=True,
            summary=(
                f"Scanned range '{page_range}' ({len(indices)} pages). "
                f"BookMemory now has {len(memory.chapters)} chapter(s), {len(memory.scenes)} scene(s), "
                f"{len(memory.characters)} character(s), {len(memory.glossary)} glossary entry(ies)."
            ),
            data={
                "scanned_count": len(memory.scanned_pages),
                "chapters": len(memory.chapters),
                "scenes": len(memory.scenes),
                "characters": len(memory.characters),
                "glossary": len(memory.glossary),
            },
        )

    def _update_book_memory(
        manual_notes: str | None = None,
        glossary_entries: list[dict[str, Any]] | None = None,
        scene_wardrobe: dict[str, Any] | None = None,
    ) -> ToolResult:
        changes: list[str] = []
        if manual_notes is not None:
            m.book_memory.manual_notes = manual_notes.strip()
            changes.append("manual_notes")
        if glossary_entries:
            by_term = {g.source_term: g for g in m.book_memory.glossary}
            for item in glossary_entries:
                if not isinstance(item, dict) or not item.get("source_term"):
                    continue
                src = str(item["source_term"]).strip()
                existing = by_term.get(src)
                trans = {
                    str(k): str(v)
                    for k, v in (item.get("translations") or {}).items()
                    if str(k).strip() and str(v).strip()
                }
                if existing:
                    existing.translations.update(trans)
                else:
                    by_term[src] = GlossaryEntry(
                        source_term=src,
                        category=item.get("category", "term"),
                        translations=trans,
                        notes=str(item.get("notes", "")),
                    )
            m.book_memory.glossary = list(by_term.values())
            changes.append(f"glossary(+{len(glossary_entries)})")
        if isinstance(scene_wardrobe, dict):
            cid = str(scene_wardrobe.get("char_id") or "").strip()
            sid = str(scene_wardrobe.get("scene_id") or "").strip()
            outfit = str(scene_wardrobe.get("outfit") or "").strip()
            if cid and sid and outfit:
                for ch in m.book_memory.characters:
                    if ch.char_id == cid:
                        ch.wardrobe_by_scene[sid] = outfit
                        changes.append(f"wardrobe({cid}.{sid})")
                        break
        m.save()
        return ToolResult(
            ok=True,
            summary=f"Updated BookMemory: {', '.join(changes) or 'no changes'}.",
            data={"updated": changes},
        )

    def _inspect_page_image(
        page_index: int,
        layer: str = "source",
        target_language: str = "",
    ) -> ToolResult:
        idx = _check_idx(page_index)
        pg = m.pages[idx]
        layer_key = layer.strip().lower()
        if layer_key == "clean":
            chosen = pg.clean_output_path
        elif layer_key == "final":
            lang = target_language or m.target_language
            chosen = pg.final_outputs.get(lang, "") or pg.final_output_path or pg.output_path
        else:
            chosen = pg.source_path
        if not chosen or not Path(chosen).exists():
            return ToolResult(
                ok=False,
                summary=f"Image for page_index={idx}, layer='{layer_key}', lang='{target_language}' does not exist yet.",
            )
        return ToolResult(
            ok=True,
            summary=f"Loaded {layer_key} image for page_index={idx} ({pg.filename}) for visual inspection.",
            data={
                "page_index": idx,
                "filename": pg.filename,
                "layer": layer_key,
                "target_language": target_language or m.target_language,
                "path": chosen,
                "scene_id": pg.scene_id,
                "page_role": pg.page_role,
            },
            image_paths=[chosen],
        )

    async def _plan_page(
        page_index: int,
        extra_guidance: str = "",
        force: bool = False,
    ) -> ToolResult:
        idx = _check_idx(page_index)
        await pipeline.analyze_pages(
            [idx],
            cancel_event=cancel_event,
            auto_understand=False,
            force=force,
            extra_guidance=extra_guidance,
        )
        pg = m.pages[idx]
        if pg.status == "error":
            return ToolResult(ok=False, summary=f"plan_page({idx}) failed: {pg.error}")
        return ToolResult(
            ok=True,
            summary=f"Planned page_index={idx} ({pg.filename}): role={pg.page_role}, scene_id={pg.scene_id}, panels={len(pg.panel_breakdown)}.",
            data={
                "page_index": idx,
                "page_role": pg.page_role,
                "chapter_id": pg.chapter_id,
                "scene_id": pg.scene_id,
                "scene_summary": pg.scene_summary,
                "panel_breakdown": [p.model_dump() for p in pg.panel_breakdown],
                "color_decisions": pg.color_decisions,
                "edit_prompt": pg.edit_prompt,
                "negative_prompt": pg.negative_prompt,
            },
        )

    def _update_page_prompt(
        page_index: int,
        edit_prompt: str,
        negative_prompt: str | None = None,
        seed: int | None = None,
    ) -> ToolResult:
        idx = _check_idx(page_index)
        pg = m.pages[idx]
        pg.edit_prompt = edit_prompt.strip()
        if negative_prompt is not None:
            pg.negative_prompt = negative_prompt.strip()
        if seed is not None:
            pg.seed = int(seed)
        if pg.edit_prompt and pg.status == "pending":
            pg.status = "analyzed"
        m.save()
        return ToolResult(
            ok=True,
            summary=f"Updated edit_prompt for page_index={idx} ({pg.filename}).",
            data={"page_index": idx, "seed": pg.seed},
        )

    async def _translate_page_bubbles(
        page_index: int,
        target_language: str,
        force_redetect: bool = False,
    ) -> ToolResult:
        idx = _check_idx(page_index)
        await pipeline.translate_pages(
            [idx],
            target_language=target_language,
            cancel_event=cancel_event,
            force=force_redetect,
            auto_retypeset=True,
        )
        pg = m.pages[idx]
        if pg.status == "error":
            return ToolResult(ok=False, summary=f"translate_page_bubbles({idx}, {target_language}) failed: {pg.error}")
        return ToolResult(
            ok=True,
            summary=f"Translated {len(pg.bubbles)} bubble(s) on page_index={idx} into {target_language}.",
            data={
                "page_index": idx,
                "target_language": target_language,
                "bubbles": [
                    {
                        "id": b.id,
                        "type": b.bubble_type,
                        "render": b.render,
                        "source": b.source_text,
                        "translated": b.translations.get(target_language, ""),
                    }
                    for b in pg.bubbles
                ],
            },
        )

    def _update_page_bubbles(page_index: int, bubbles: list[dict[str, Any]]) -> ToolResult:
        idx = _check_idx(page_index)
        pg = m.pages[idx]
        pg.bubbles = [BubbleItem.model_validate(b) for b in bubbles]
        m.save()
        return ToolResult(
            ok=True,
            summary=f"Saved {len(pg.bubbles)} bubble(s) for page_index={idx}.",
            data={"page_index": idx, "count": len(pg.bubbles)},
        )

    async def _render_pages_batch_gpu(
        page_indices: list[int] | None = None,
        page_index: int | None = None,
        force: bool = False,
    ) -> ToolResult:
        raw_list: list[int] = []
        if page_indices:
            raw_list.extend(int(i) for i in page_indices)
        elif page_index is not None:
            raw_list.append(int(page_index))
        if not raw_list:
            return ToolResult(ok=False, summary="Provide page_indices (list of 0-based ints).")
        indices = [_check_idx(i) for i in raw_list]
        await pipeline.render_pages(indices, cancel_event=cancel_event, force=force)
        results = []
        errors = []
        for idx in indices:
            pg = m.pages[idx]
            if pg.status == "error":
                errors.append(f"{idx}: {pg.error}")
            results.append(
                {
                    "page_index": idx,
                    "clean_output_path": pg.clean_output_path,
                    "final_output_path": pg.final_output_path,
                    "available_langs": list(pg.final_outputs.keys()),
                    "elapsed_comfy_s": pg.elapsed_comfy_s,
                }
            )
        return ToolResult(
            ok=len(errors) == 0,
            summary=(
                f"Batch rendered {len(indices)} page(s) in ComfyUI and freed VRAM via /free."
                if not errors
                else f"Batch render completed with {len(errors)} error(s): {'; '.join(errors)}"
            ),
            data={"rendered": results, "errors": errors},
        )

    def _retypeset_page_cpu(page_index: int, target_language: str) -> ToolResult:
        idx = _check_idx(page_index)
        out_path = pipeline.retypeset_page(idx, target_language=target_language)
        pg = m.pages[idx]
        return ToolResult(
            ok=True,
            summary=f"CPU retypeset page_index={idx} -> {target_language} in {pg.elapsed_typeset_s}s ({out_path.name}).",
            data={
                "page_index": idx,
                "target_language": target_language,
                "output_path": str(out_path),
                "elapsed_typeset_s": pg.elapsed_typeset_s,
            },
        )

    def _finish_task(summary: str, verified_pages: list[int] | None = None) -> ToolResult:
        return ToolResult(
            ok=True,
            summary=summary.strip() or "Completed.",
            data={"__finish__": True, "verified_pages": list(verified_pages or [])},
        )

    def _inspect_panel_crop(
        page_index: int,
        panel_index: int,
        layer: str = "rendered",
    ) -> ToolResult:
        idx = _check_idx(page_index)
        p_idx = int(panel_index)
        pg = m.pages[idx]
        layer_key = layer.strip().lower()
        if layer_key == "source":
            from ..panels import crop_panel, detect_manga_panels

            layout = detect_manga_panels(Path(pg.source_path))
            dp = next((d for d in layout if d.panel_index == p_idx), None)
            if dp is None:
                return ToolResult(ok=False, summary=f"Panel {p_idx} not found on page {idx}.")
            crop_dir = Path(m.output_dir) / "panels" / "_inspect"
            crop_dir.mkdir(parents=True, exist_ok=True)
            out_crop = crop_dir / f"src_{idx:04d}_p{p_idx:02d}.png"
            out_crop.write_bytes(crop_panel(Path(pg.source_path), dp))
            chosen = str(out_crop)
        else:
            art = pg.panel_artifacts.get(p_idx)
            chosen = art.image_path if (art and art.image_path and Path(art.image_path).exists()) else ""
            if not chosen:
                return ToolResult(ok=False, summary=f"No rendered artifact for page {idx} panel {p_idx}.")
        return ToolResult(
            ok=True,
            summary=f"Loaded {layer_key} crop for page_index={idx}, panel_index={p_idx}.",
            data={"page_index": idx, "panel_index": p_idx, "layer": layer_key, "path": chosen},
            image_paths=[chosen],
        )

    def _update_character_profile(
        char_id: str,
        patch: dict[str, Any],
        reason: str = "",
        lock: bool = False,
    ) -> ToolResult:
        prof = pipeline.update_character_override(char_id, patch, reason=reason, locked=bool(lock))
        return ToolResult(
            ok=True,
            summary=f"Updated character profile override for '{prof.char_id}' ({prof.canonical_name}, locked={bool(lock)}).",
            data={"char_id": prof.char_id, "locked": bool(lock), "profile": prof.model_dump()},
        )

    def _update_panel_plan(
        page_index: int,
        panel_index: int,
        patch: dict[str, Any],
    ) -> ToolResult:
        idx = _check_idx(page_index)
        updated = pipeline.update_panel_plan(idx, int(panel_index), patch)
        return ToolResult(
            ok=True,
            summary=f"Updated panel plan page_index={idx}, panel_index={panel_index}.",
            data={"page_index": idx, "panel": updated.model_dump()},
        )

    def _validate_page_gate(page_index: int) -> ToolResult:
        idx = _check_idx(page_index)
        report = pipeline.validate_page_plan(idx)
        return ToolResult(
            ok=report.passed,
            summary=report.summary_text(),
            data=report.model_dump(),
        )

    async def _audit_page_panels(
        page_index: int,
        panel_indices: list[int] | None = None,
    ) -> ToolResult:
        idx = _check_idx(page_index)
        audits = await pipeline.audit_page_panels(idx, panel_indices=panel_indices, cancel_event=cancel_event)
        failed = [a.panel_index for a in audits if a.verdict == "fail"]
        uncertain = [a.panel_index for a in audits if a.verdict == "uncertain"]
        pg = m.pages[idx]
        all_passed = pg.verification_status == "verified"
        return ToolResult(
            ok=True,
            summary=(
                f"Audited {len(audits)} item(s) on page {idx}; "
                f"verification_status={pg.verification_status}, failed={failed}, uncertain={uncertain}."
            ),
            data={
                "page_index": idx,
                "verification_status": pg.verification_status,
                "failed_panels": failed,
                "uncertain_panels": uncertain,
                "all_passed": all_passed,
                "audits": [a.model_dump() for a in audits],
            },
        )

    async def _repair_panels_gpu(
        page_index: int,
        panel_indices: list[int],
    ) -> ToolResult:
        idx = _check_idx(page_index)
        out_path = await pipeline.repair_panels(idx, panel_indices, cancel_event=cancel_event)
        return ToolResult(
            ok=True,
            summary=f"Repaired panel(s) {panel_indices} on page {idx} and re-composited untouched panels -> {out_path.name}.",
            data={"page_index": idx, "repaired_panels": panel_indices, "output_path": str(out_path)},
        )

    reg.register(
        ToolSpec(
            name="get_project_overview",
            description="Inspect project metadata, active style/language/text_mode, page counts, and BookMemory readiness.",
            parameters={"type": "object", "properties": {}},
            handler=_get_project_overview,
        )
    )
    reg.register(
        ToolSpec(
            name="query_book_memory",
            description="Read structured BookMemory sections or get the chapter-isolated ContextSlice for a specific 0-based page_index.",
            parameters={
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": ["summary", "chapters", "characters", "scenes", "glossary", "context_slice"],
                    },
                    "page_index": {"type": "integer", "description": "0-based page index (required for context_slice)"},
                },
                "required": ["section"],
            },
            handler=_query_book_memory,
        )
    )
    reg.register(
        ToolSpec(
            name="scan_book_pages",
            description="Run Map-Reduce whole-book understanding over a 1-based page range (e.g. '1-8') and update BookMemory.",
            parameters={
                "type": "object",
                "properties": {
                    "page_range": {"type": "string", "description": "1-based page range like '1-8' or 'all'"},
                    "force": {"type": "boolean", "default": False},
                },
                "required": ["page_range"],
            },
            handler=_scan_book_pages,
        )
    )
    reg.register(
        ToolSpec(
            name="update_book_memory",
            description="Update durable BookMemory with manual notes, bilingual glossary entries, or a scene-specific character wardrobe.",
            parameters={
                "type": "object",
                "properties": {
                    "manual_notes": {"type": "string"},
                    "glossary_entries": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                    "scene_wardrobe": {
                        "type": "object",
                        "properties": {
                            "char_id": {"type": "string"},
                            "scene_id": {"type": "string"},
                            "outfit": {"type": "string"},
                        },
                    },
                },
            },
            handler=_update_book_memory,
        )
    )
    reg.register(
        ToolSpec(
            name="inspect_page_image",
            description="Attach a page image (source, clean textless render, or final typeset render) for visual inspection on the next turn.",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer", "description": "0-based page index"},
                    "layer": {"type": "string", "enum": ["source", "clean", "final"], "default": "source"},
                    "target_language": {"type": "string", "description": "Language code when layer='final' (e.g. 'zh-CN', 'en')"},
                },
                "required": ["page_index"],
            },
            handler=_inspect_page_image,
        )
    )
    reg.register(
        ToolSpec(
            name="plan_page",
            description="Plan one manga page (0-based page_index) using BookMemory ContextSlice, outputting panel breakdown, colors, and grounded ComfyUI edit prompt.",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer"},
                    "extra_guidance": {"type": "string", "description": "Optional repair or framing note"},
                    "force": {"type": "boolean", "default": False},
                },
                "required": ["page_index"],
            },
            handler=_plan_page,
        )
    )
    reg.register(
        ToolSpec(
            name="update_page_prompt",
            description="Surgically update a page's edit_prompt, negative_prompt, or seed.",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer"},
                    "edit_prompt": {"type": "string"},
                    "negative_prompt": {"type": "string"},
                    "seed": {"type": "integer"},
                },
                "required": ["page_index", "edit_prompt"],
            },
            handler=_update_page_prompt,
        )
    )
    reg.register(
        ToolSpec(
            name="translate_page_bubbles",
            description="Detect and/or translate all speech bubbles on a page into target_language using BookMemory glossary (auto-retypesets if clean render exists).",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer"},
                    "target_language": {"type": "string", "description": "e.g. 'zh-CN', 'zh-TW', 'en', 'ja', 'ko'"},
                    "force_redetect": {"type": "boolean", "default": False},
                },
                "required": ["page_index", "target_language"],
            },
            handler=_translate_page_bubbles,
        )
    )
    reg.register(
        ToolSpec(
            name="update_page_bubbles",
            description="Save edited bubble items (bboxes, translations, render flags) for a page.",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer"},
                    "bubbles": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["page_index", "bubbles"],
            },
            handler=_update_page_bubbles,
        )
    )
    reg.register(
        ToolSpec(
            name="render_pages_batch_gpu",
            description="Unloads LLM VRAM, acquires cooperative GPU lease, batch-renders ALL requested 0-based page_indices in ComfyUI with hot weights & same-scene anchoring, then automatically frees ComfyUI VRAM via POST /free.",
            parameters={
                "type": "object",
                "properties": {
                    "page_indices": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "List of 0-based page indices to render together in one hot-VRAM batch.",
                    },
                    "page_index": {"type": "integer", "description": "Optional single 0-based page index shortcut."},
                    "force": {"type": "boolean", "default": False},
                },
            },
            handler=_render_pages_batch_gpu,
        )
    )
    reg.register(
        ToolSpec(
            name="retypeset_page_cpu",
            description="Instant CPU-only Pillow re-typesetting onto the existing clean base image for target_language (zero GPU cost).",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer"},
                    "target_language": {"type": "string"},
                },
                "required": ["page_index", "target_language"],
            },
            handler=_retypeset_page_cpu,
        )
    )
    reg.register(
        ToolSpec(
            name="inspect_panel_crop",
            description="Inspect a single panel crop (source or rendered artifact) on the next turn.",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer"},
                    "panel_index": {"type": "integer"},
                    "layer": {"type": "string", "enum": ["source", "rendered", "clean"], "default": "rendered"},
                },
                "required": ["page_index", "panel_index"],
            },
            handler=_inspect_panel_crop,
        )
    )
    reg.register(
        ToolSpec(
            name="update_character_profile",
            description="Apply a locked director override to a BookMemory character profile (survives Reduce re-runs and invalidates stale anchors).",
            parameters={
                "type": "object",
                "properties": {
                    "char_id": {"type": "string"},
                    "patch": {"type": "object"},
                    "reason": {"type": "string"},
                },
                "required": ["char_id", "patch"],
            },
            handler=_update_character_profile,
        )
    )
    reg.register(
        ToolSpec(
            name="update_panel_plan",
            description="Surgically patch one panel's plan (scene_id, actors, subject_gender, edit_prompt, etc.).",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer"},
                    "panel_index": {"type": "integer"},
                    "patch": {"type": "object"},
                },
                "required": ["page_index", "panel_index", "patch"],
            },
            handler=_update_panel_plan,
        )
    )
    reg.register(
        ToolSpec(
            name="validate_page_gate",
            description="Run the deterministic Pre-Render Director Gate on one page (zero GPU/LLM cost).",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer"},
                },
                "required": ["page_index"],
            },
            handler=_validate_page_gate,
        )
    )
    reg.register(
        ToolSpec(
            name="audit_page_panels",
            description="Run structured VLM visual audit comparing source crops vs rendered panel artifacts and promote passed anchors.",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer"},
                    "panel_indices": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["page_index"],
            },
            handler=_audit_page_panels,
        )
    )
    reg.register(
        ToolSpec(
            name="repair_panels_gpu",
            description="Re-render ONLY the specified defective panel_indices on one page and re-composite untouched panels on CPU.",
            parameters={
                "type": "object",
                "properties": {
                    "page_index": {"type": "integer"},
                    "panel_indices": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["page_index", "panel_indices"],
            },
            handler=_repair_panels_gpu,
        )
    )
    async def _plan_whole_book(page_range: str = "", force: bool = False) -> ToolResult:
        indices = parse_page_range(page_range, len(m.pages)) if page_range.strip() else None
        summary = await pipeline.plan_whole_book(
            page_indices=indices,
            cancel_event=cancel_event,
            force=force,
        )
        return ToolResult(
            ok=True,
            summary=(
                f"Whole-book director plan ready: {summary['planned']}/{summary['total']} planned, "
                f"{len(summary['gate_blocked'])} gate-blocked."
            ),
            data=summary,
        )

    reg.register(
        ToolSpec(
            name="plan_whole_book",
            description="Generate the one-shot batched Director Plan across the whole book (or a 1-based page_range): Map -> Reduce -> batched multi-page plans -> Pre-Render Gate.",
            parameters={
                "type": "object",
                "properties": {
                    "page_range": {"type": "string", "description": "Optional 1-based range like '1-8' or empty for all pages."},
                    "force": {"type": "boolean"},
                },
            },
            handler=_plan_whole_book,
        )
    )
    reg.register(
        ToolSpec(
            name="finish_task",
            description="Finish the multi-turn director session with a clear summary and list of verified 0-based page indices.",
            parameters={
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "verified_pages": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["summary"],
            },
            handler=_finish_task,
        )
    )

    return reg
