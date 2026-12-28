"""Local OpenAI-compatible Multimodal LLM (VLM) client for Manga Remake Studio."""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import httpx
from PIL import Image
from pydantic import BaseModel, Field

from .config import DEFAULT_LLM_PROBE_URLS, normalize_llm_base_url
from .memory import (
    BookMemory,
    ChapterRecord,
    CharacterProfile,
    ContextSlice,
    GlossaryEntry,
    PageRole,
    PageScanNote,
    PanelDetail,
    SceneRecord,
    sanitize_negative_prompt,
)
from .styles import StylePreset, TextMode, text_mode_prompt_instruction

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_VALID_ROLES = {"cover", "frontispiece", "chapter_title", "story", "credits", "extra", "blank"}
_VALID_ENV = {"outdoor", "indoor", "mixed", "unknown"}


class PagePlan(BaseModel):
    page_role: PageRole = "story"
    page_type: str = "story"
    chapter_id: str = ""
    scene_id: str = ""
    dialogue_read: list[str] = Field(default_factory=list)
    panel_breakdown: list[PanelDetail] = Field(default_factory=list)
    color_decisions: dict[str, str] = Field(default_factory=dict)
    scene_summary: str = ""
    characters_present: list[str] = Field(default_factory=list)
    edit_prompt: str
    negative_prompt: str = ""


def _coerce_role(raw: Any) -> PageRole:
    val = str(raw or "story").strip().lower().replace("-", "_").replace(" ", "_")
    if val in _VALID_ROLES:
        return val  # type: ignore[return-value]
    if "cover" in val or "jacket" in val:
        return "cover"
    if "front" in val or "pinup" in val or "color_page" in val:
        return "frontispiece"
    if "title" in val or "toc" in val or "contents" in val:
        return "chapter_title"
    if "credit" in val or "colophon" in val or "afterword" in val:
        return "credits"
    if "blank" in val:
        return "blank"
    if "extra" in val or "bonus" in val or "omake" in val:
        return "extra"
    return "story"


def _coerce_env(raw: Any) -> str:
    val = str(raw or "unknown").strip().lower()
    if val in _VALID_ENV:
        return val
    if "out" in val and "in" in val:
        return "mixed"
    if "out" in val or "beach" in val or "street" in val or "sky" in val:
        return "outdoor"
    if "in" in val or "office" in val or "room" in val or "gym" in val:
        return "indoor"
    return "unknown"


def _coerce_int(raw: Any, default: int = 0) -> int:
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def encode_image_for_vlm(path: Path, max_side: int = 1024, quality: int = 88) -> str:
    """Load an image, normalize to RGB over white, resize, and return a JPEG data URI."""
    with Image.open(path) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = img.convert("RGB")

        w, h = rgb.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            rgb = rgb.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS,
            )

        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"


def parse_llm_json(raw_text: str) -> dict:
    """Extract and parse a JSON object from LLM output, stripping thinking blocks and fences."""
    if not raw_text or not raw_text.strip():
        raise ValueError("LLM returned empty content.")

    cleaned = _THINK_RE.sub("", raw_text).strip()
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not locate JSON object in LLM response: {cleaned[:240]}")

    candidate = cleaned[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in LLM response: {exc}: {candidate[:240]}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}.")
    return parsed


class LocalVLMClient:
    """Client for OpenAI-compatible multimodal LLMs (llama.cpp, local-inference, Ollama, LM Studio)."""

    def __init__(
        self,
        base_url: str = "",
        api_key: str = "local",
        model: str = "",
        max_image_side: int = 1024,
        temperature: float = 0.4,
        timeout_seconds: int = 240,
    ) -> None:
        self.configured_base_url = normalize_llm_base_url(base_url) if base_url else ""
        self.api_key = api_key or "local"
        self.configured_model = model.strip()
        self.max_image_side = max_image_side
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def probe(self) -> dict:
        """Discover a working OpenAI-compatible endpoint and list available models."""
        candidates = (
            [self.configured_base_url]
            if self.configured_base_url
            else list(DEFAULT_LLM_PROBE_URLS)
        )
        errors: list[str] = []
        async with httpx.AsyncClient(timeout=httpx.Timeout(4.0)) as client:
            for url in candidates:
                try:
                    resp = await client.get(f"{url}/models", headers=self._headers())
                    if resp.status_code != 200:
                        errors.append(f"{url}: HTTP {resp.status_code}")
                        continue
                    body = resp.json()
                    models = [
                        item["id"]
                        for item in body.get("data", [])
                        if isinstance(item, dict) and item.get("id")
                    ]
                    if self.configured_model and (not models or self.configured_model in models):
                        active = self.configured_model
                    elif models:
                        preferred = ("heretic", "abliterated", "uncensored", "dolphin")
                        active = next(
                            (
                                m_id
                                for pat in preferred
                                for m_id in models
                                if pat in m_id.lower()
                            ),
                            models[0],
                        )
                    else:
                        active = self.configured_model
                    return {
                        "ok": bool(models or self.configured_model),
                        "base_url": url,
                        "models": models,
                        "active_model": active,
                        "error": None if (models or self.configured_model) else "No models listed.",
                    }
                except Exception as exc:
                    errors.append(f"{url}: {exc}")

        return {
            "ok": False,
            "base_url": self.configured_base_url or "",
            "models": [],
            "active_model": "",
            "error": "; ".join(errors) if errors else "No LLM endpoint reachable.",
        }

    async def _resolve_endpoint(self) -> tuple[str, str]:
        info = await self.probe()
        if not info["ok"]:
            raise RuntimeError(f"Local VLM unreachable: {info['error']}")
        if not info["active_model"]:
            raise RuntimeError("No active model available on local VLM server.")
        return info["base_url"], info["active_model"]

    async def unload_vram(self) -> bool:
        """Best-effort VRAM release before handing GPU to ComfyUI batch rendering."""
        info = await self.probe()
        if not info["ok"]:
            return False
        base_url: str = info["base_url"]
        model_id: str = info["active_model"]
        # local-inference (:30500) unloads router weights before returning each response.
        if ":30500" in base_url:
            return True
        if ":11434" in base_url and model_id:
            ollama_root = base_url.removesuffix("/v1")
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
                    resp = await client.post(
                        f"{ollama_root}/api/generate",
                        json={"model": model_id, "keep_alive": 0},
                    )
                    return resp.status_code == 200
            except Exception:
                return False
        return True

    async def chat_json(
        self,
        messages: list[dict],
        max_tokens: int = 1600,
        temperature: float | None = None,
    ) -> dict:
        """Public wrapper sending a chat completion request and parsing a single JSON object."""
        base_url, model_id = await self._resolve_endpoint()
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        timeout = httpx.Timeout(float(self.timeout_seconds), connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
            if resp.status_code >= 400:
                detail = resp.text[:400]
                raise RuntimeError(f"VLM chat error (HTTP {resp.status_code}): {detail}")
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("VLM returned no choices.")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return parse_llm_json(str(content))

    async def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 1600,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Call OpenAI-compatible /chat/completions with native tool_calls and JSON fallback."""
        base_url, model_id = await self._resolve_endpoint()
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        timeout = httpx.Timeout(float(self.timeout_seconds), connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
            if resp.status_code >= 400:
                detail = resp.text[:400]
                raise RuntimeError(f"VLM tool chat error (HTTP {resp.status_code}): {detail}")
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("VLM returned no choices.")
        msg = choices[0].get("message") or {}
        raw_content = msg.get("content") or ""
        if isinstance(raw_content, list):
            raw_content = "".join(
                part.get("text", "") for part in raw_content if isinstance(part, dict)
            )
        content = _THINK_RE.sub("", str(raw_content)).strip()

        parsed_calls: list[dict[str, Any]] = []
        for pos, tc in enumerate(msg.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    try:
                        args = parse_llm_json(raw_args)
                    except ValueError:
                        args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            if not isinstance(args, dict):
                args = {}
            parsed_calls.append(
                {
                    "id": str(tc.get("id") or f"call_{pos + 1}"),
                    "name": name,
                    "arguments": args,
                }
            )

        # Fallback for backends that emit JSON tool instructions in message content.
        if not parsed_calls and content:
            try:
                cand = parse_llm_json(content)
                tool_name = str(cand.get("tool") or cand.get("name") or "").strip()
                if tool_name and isinstance(cand.get("arguments"), dict):
                    parsed_calls.append(
                        {
                            "id": "call_fallback_1",
                            "name": tool_name,
                            "arguments": cand["arguments"],
                        }
                    )
                    content = ""
            except ValueError:
                pass

        return {
            "content": content,
            "tool_calls": parsed_calls,
            "usage": data.get("usage") or {},
        }

    async def scan_pages_chunk(
        self,
        chunk_pages: list[tuple[int, Path, str]],
        total_pages: int,
        prev_chunk_state: str = "",
        max_side: int = 768,
    ) -> tuple[list[PageScanNote], str]:
        """Map stage: scan a batch of 1-8 manga pages with rolling state from previous chunk."""
        if not chunk_pages:
            return [], prev_chunk_state

        expected_indices = [idx for idx, _, _ in chunk_pages]
        system_prompt = (
            "You are a forensic manga editor performing an objective, artistic-adaptation inventory of a book or anthology. "
            "Do not omit or sanitize visible athletic uniforms, swimwear, or mature artistic details; describe facts neutrally. "
            "Read ALL visible dialogue accurately (Chinese, Japanese, English, Korean) and inspect ONLY what is "
            "ACTUALLY drawn on each page. "
            "CRITICAL: Full-color covers, anthology covers showing characters from multiple unrelated stories, "
            "table-of-contents pages, and pinup frontispieces MUST be classified as 'cover' or 'frontispiece' — "
            "NEVER as 'story'. Do NOT merge cover outfits or bib numbers onto story pages! "
            "Respond strictly with a single valid JSON object."
        )

        page_list_desc = "\n".join(
            f"- Image {pos + 1}: page_index={idx} (human page #{idx + 1}/{total_pages}, filename={fname})"
            for pos, (idx, _p, fname) in enumerate(chunk_pages)
        )
        state_block = (
            f"Compressed state from previous chunk:\n{prev_chunk_state.strip()}\n\n"
            if prev_chunk_state.strip()
            else ""
        )

        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"{state_block}"
                    f"Inspect these {len(chunk_pages)} manga pages IN ORDER:\n{page_list_desc}\n\n"
                    "For EACH page record:\n"
                    "1. Exact 0-based `page_index` matching the list above.\n"
                    "2. `page_role`: one of cover | frontispiece | chapter_title | story | credits | extra | blank.\n"
                    "3. `chapter_hint`: story title/chapter name (keep separate stories in an anthology distinct!).\n"
                    "4. `scene_hint`: concise scene tag (if top & bottom panels switch locations, name both like 'beach_volleyball -> office').\n"
                    "5. `is_scene_transition`: true if location/time/outfit changes mid-page OR from the previous page.\n"
                    "6. `dialogue_snippets`: verbatim key dialogue lines read character-by-character from speech bubbles in the original script (do NOT translate or guess phonetically; max 10 items).\n"
                    "7. `visible_outfits`: exact clothing CUT and details visibly drawn (e.g. 'two-piece midriff-baring beach volleyball sports top and bikini-cut athletic briefs', 'high school blazer with ribbon and pleated skirt', 'red track singlet #115').\n"
                    "8. `visible_environment`: exact location, indoor vs outdoor, ground/floor material — examine ground texture carefully (e.g. splashing sand/outdoor dirt vs flat wooden floorboards, open sky/stadium bleachers vs enclosed indoor ceiling) and describe ONLY what is actually visible.\n"
                    "9. `beat_summary`: concise 1-2 sentence plot/action summary.\n\n"
                    "Return JSON with exactly these keys:\n"
                    "{\n"
                    '  "pages": [\n'
                    "    {\n"
                    '      "page_index": 0,\n'
                    '      "page_role": "cover",\n'
                    '      "chapter_hint": "",\n'
                    '      "scene_hint": "",\n'
                    '      "is_scene_transition": false,\n'
                    '      "dialogue_snippets": [],\n'
                    '      "visible_outfits": [],\n'
                    '      "visible_environment": "",\n'
                    '      "beat_summary": ""\n'
                    "    }\n"
                    "  ],\n"
                    '  "chunk_state_summary": "concise <=120 word rolling state: active chapter, current scene, characters seen, and exact boundary facts for the next chunk"\n'
                    "}"
                ),
            }
        ]

        for idx, path, fname in chunk_pages:
            uri = encode_image_for_vlm(path, max_side=max_side, quality=84)
            user_content.append(
                {"type": "text", "text": f"[Image for page_index={idx}, file={fname}]"}
            )
            user_content.append({"type": "image_url", "image_url": {"url": uri}})

        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=2200,
            temperature=0.2,
        )

        raw_pages = raw.get("pages") or []
        notes_by_idx: dict[int, PageScanNote] = {}
        expected_set = set(expected_indices)

        for pos, item in enumerate(raw_pages):
            if not isinstance(item, dict):
                continue
            r_idx = item.get("page_index")
            mapped_idx: int | None = None
            if r_idx is not None:
                cand = _coerce_int(r_idx, -999)
                if cand in expected_set:
                    mapped_idx = cand
                elif (cand - 1) in expected_set:
                    mapped_idx = cand - 1
            if mapped_idx is None and pos < len(expected_indices):
                mapped_idx = expected_indices[pos]
            if mapped_idx is None:
                continue

            notes_by_idx[mapped_idx] = PageScanNote(
                page_index=mapped_idx,
                page_role=_coerce_role(item.get("page_role")),
                chapter_hint=str(item.get("chapter_hint", "")).strip(),
                scene_hint=str(item.get("scene_hint", "")).strip(),
                is_scene_transition=bool(item.get("is_scene_transition", False)),
                dialogue_snippets=[
                    str(x).strip()
                    for x in (item.get("dialogue_snippets") or [])
                    if str(x).strip()
                ][:12],
                visible_outfits=[
                    str(x).strip()
                    for x in (item.get("visible_outfits") or [])
                    if str(x).strip()
                ][:8],
                visible_environment=str(item.get("visible_environment", "")).strip(),
                beat_summary=str(item.get("beat_summary", "")).strip(),
            )

        # Guarantee every page in the chunk has a note entry.
        notes = [
            notes_by_idx.get(
                idx,
                PageScanNote(page_index=idx, page_role="story", beat_summary=""),
            )
            for idx in expected_indices
        ]
        summary = str(raw.get("chunk_state_summary", "")).strip() or prev_chunk_state
        return notes, summary

    async def synthesize_book_memory(
        self,
        page_notes: list[PageScanNote],
        manual_notes: str = "",
        target_languages: list[str] | None = None,
    ) -> BookMemory:
        """Reduce stage: synthesize page scan notes into a chapter-isolated BookMemory."""
        if not page_notes:
            raise ValueError("At least one page scan note is required to synthesize BookMemory.")

        langs = target_languages or ["zh-CN", "en"]
        notes_payload = [n.model_dump() for n in sorted(page_notes, key=lambda x: x.page_index)]

        system_prompt = (
            "You are a narrative & visual continuity architect building an authoritative BookMemory JSON "
            "from per-page scan notes. "
            "STRICT ISOLATION RULES:\n"
            "1. Keep non-story pages (cover, frontispiece, chapter_title, credits, extra) OUTSIDE story scenes.\n"
            "2. If this is an anthology with multiple stories, separate them into distinct chapters with exact "
            "0-based [start_page, end_page] bounds.\n"
            "3. Assign every character ONLY the `chapter_ids` where they ACTUALLY appear in story pages — "
            "NEVER mix a cover-only character from story B into story A!\n"
            "4. Keep physical `appearance` strictly separate from `wardrobe_by_scene` (keyed by `scene_id`).\n"
            "5. If a single page contains an intra-page scene transition (e.g. outdoor beach volleyball top -> "
            "indoor office school uniform bottom), create TWO SceneRecords whose page ranges both include that page.\n"
            "6. Build a clean multilingual `glossary` (proper nouns, school names, character names, coaches, sports/terms) "
            f"with translations for: {', '.join(langs)}.\n"
            "Respond strictly with a single valid JSON object."
        )

        user_text = (
            f"Per-page scan notes ({len(notes_payload)} pages, 0-based page_index):\n"
            f"{json.dumps(notes_payload, ensure_ascii=False, indent=2)}\n"
            f"{f'\nExisting user notes:\n{manual_notes}' if manual_notes.strip() else ''}\n\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "book_title": "",\n'
            '  "source_language": "zh-CN | zh-TW | ja | en | ko | mixed",\n'
            '  "is_anthology": true,\n'
            '  "chapters": [\n'
            "    {\n"
            '      "chapter_id": "ch1",\n'
            '      "title": "story title",\n'
            '      "start_page": 2,\n'
            '      "end_page": 7,\n'
            '      "genre_and_tone": "",\n'
            '      "summary": "",\n'
            '      "setting_summary": ""\n'
            "    }\n"
            "  ],\n"
            '  "scenes": [\n'
            "    {\n"
            '      "scene_id": "ch1_s1_beach",\n'
            '      "chapter_id": "ch1",\n'
            '      "start_page": 2,\n'
            '      "end_page": 3,\n'
            '      "location": "outdoor beach volleyball stadium",\n'
            '      "indoor_or_outdoor": "outdoor",\n'
            '      "ground_and_props": "bright white beach sand, volleyball net, bleachers",\n'
            '      "lighting_and_atmosphere": "bright natural sunlight, sharp outdoor sky light",\n'
            '      "wardrobe_rules": "two-piece midriff-baring beach volleyball uniform (sports top + bikini-cut bottoms)",\n'
            '      "summary": ""\n'
            "    }\n"
            "  ],\n"
            '  "characters": [\n'
            "    {\n"
            '      "char_id": "akira_kase",\n'
            '      "canonical_name": "加濑晶 / Akira Kase",\n'
            '      "aliases": ["加瀬晶", "加瀨同學"],\n'
            '      "chapter_ids": ["ch1"],\n'
            '      "gender_and_pronouns": "female (she/her)",\n'
            '      "speech_style": "athletic, composed, slightly guarded",\n'
            '      "appearance": "short cropped dark hair, dark sharp eyes, athletic build (physical traits ONLY)",\n'
            '      "wardrobe_by_scene": {\n'
            '        "ch1_s1_beach": "two-piece midriff-baring beach volleyball sports top + bikini-cut bottoms",\n'
            '        "ch1_s2_office": "high school blazer, white dress shirt, ribbon tie, pleated skirt"\n'
            "      }\n"
            "    }\n"
            "  ],\n"
            '  "glossary": [\n'
            "    {\n"
            '      "source_term": "西澤高",\n'
            '      "category": "org",\n'
            '      "translations": {"zh-CN": "西泽高", "en": "Nishizawa High"},\n'
            '      "notes": "high school"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            max_tokens=3000,
            temperature=0.2,
        )

        chapters = [
            ChapterRecord(
                chapter_id=str(c.get("chapter_id") or f"ch{i + 1}").strip(),
                title=str(c.get("title", "")).strip() or f"Chapter {i + 1}",
                start_page=_coerce_int(c.get("start_page"), 0),
                end_page=_coerce_int(c.get("end_page"), 0),
                genre_and_tone=str(c.get("genre_and_tone", "")).strip(),
                summary=str(c.get("summary", "")).strip(),
                setting_summary=str(c.get("setting_summary", "")).strip(),
            )
            for i, c in enumerate(raw.get("chapters") or [])
            if isinstance(c, dict)
        ]

        scenes = [
            SceneRecord(
                scene_id=str(s.get("scene_id") or f"s{i + 1}").strip(),
                chapter_id=str(s.get("chapter_id", "")).strip(),
                start_page=_coerce_int(s.get("start_page"), 0),
                end_page=_coerce_int(s.get("end_page"), 0),
                location=str(s.get("location", "")).strip(),
                indoor_or_outdoor=_coerce_env(s.get("indoor_or_outdoor")),  # type: ignore[arg-type]
                ground_and_props=str(s.get("ground_and_props", "")).strip(),
                lighting_and_atmosphere=str(s.get("lighting_and_atmosphere", "")).strip(),
                wardrobe_rules=str(s.get("wardrobe_rules", "")).strip(),
                summary=str(s.get("summary", "")).strip(),
            )
            for i, s in enumerate(raw.get("scenes") or [])
            if isinstance(s, dict)
        ]

        characters = [
            CharacterProfile(
                char_id=str(ch.get("char_id") or f"char_{i + 1}").strip(),
                canonical_name=str(ch.get("canonical_name", "")).strip() or f"Character {i + 1}",
                aliases=[str(a).strip() for a in (ch.get("aliases") or []) if str(a).strip()],
                chapter_ids=[
                    str(cid).strip() for cid in (ch.get("chapter_ids") or []) if str(cid).strip()
                ],
                gender_and_pronouns=str(ch.get("gender_and_pronouns", "")).strip(),
                speech_style=str(ch.get("speech_style", "")).strip(),
                appearance=str(ch.get("appearance", "")).strip(),
                wardrobe_by_scene={
                    str(k).strip(): str(v).strip()
                    for k, v in (ch.get("wardrobe_by_scene") or {}).items()
                    if str(k).strip() and str(v).strip()
                },
            )
            for i, ch in enumerate(raw.get("characters") or [])
            if isinstance(ch, dict)
        ]

        glossary: list[GlossaryEntry] = []
        for g in raw.get("glossary") or []:
            if not isinstance(g, dict):
                continue
            src = str(g.get("source_term", "")).strip()
            if not src:
                continue
            cat = str(g.get("category", "term")).strip().lower()
            if cat not in ("character", "place", "org", "term", "other"):
                cat = "term"
            trans = {
                str(k).strip(): str(v).strip()
                for k, v in (g.get("translations") or {}).items()
                if str(k).strip() and str(v).strip()
            }
            glossary.append(
                GlossaryEntry(
                    source_term=src,
                    category=cat,  # type: ignore[arg-type]
                    translations=trans,
                    notes=str(g.get("notes", "")).strip(),
                )
            )

        sorted_notes = sorted(page_notes, key=lambda n: n.page_index)
        return BookMemory(
            book_title=str(raw.get("book_title", "")).strip(),
            source_language=str(raw.get("source_language", "")).strip(),
            is_anthology=bool(raw.get("is_anthology", False)),
            scanned_pages=[n.page_index for n in sorted_notes],
            page_notes=sorted_notes,
            chapters=chapters,
            characters=characters,
            scenes=scenes,
            glossary=glossary,
            manual_notes=manual_notes,
        )

    async def plan_page_edit(
        self,
        page_path: Path,
        page_index: int,
        total_pages: int,
        style: StylePreset,
        text_mode: TextMode,
        context_slice: ContextSlice,
        custom_style: str = "",
        has_style_ref: bool = False,
        target_language: str = "",
        extra_guidance: str = "",
    ) -> PagePlan:
        """Analyze one manga page with chapter-isolated rolling context and write a grounded edit prompt."""
        target_style = custom_style.strip() if style.id == "custom" else style.style_directive
        if not target_style:
            raise ValueError("Custom style prompt cannot be empty when using the 'custom' preset.")
        if style.id != "custom" and custom_style.strip():
            target_style = f"{target_style} Additional style direction: {custom_style.strip()}"

        text_rule = text_mode_prompt_instruction(text_mode)
        context_text = context_slice.to_prompt_text(target_language)
        ref_note = (
            "A second reference image (<image2>) from the SAME scene is provided for visual consistency "
            "(actor likeness, color grading, lighting, and texture). Explicitly instruct the model to stay "
            "consistent with <image2>'s rendering style, lighting, and character appearance while strictly "
            "keeping the current page's layout and panel contents."
            if has_style_ref
            else ""
        )

        system_prompt = (
            "You are a senior film director and prompt engineer for Qwen-Image-2.1 manga remaking. "
            "GROUND-TRUTH VISUAL RULE: Always inspect the ACTUAL input manga page pixel-by-pixel FIRST. "
            "Record every visible panel's exact location, indoor/outdoor lighting, ground material, "
            "and clothing cut (two-piece midriff-baring uniform vs one-piece jersey vs school blazer & pleated skirt). "
            "NEVER hallucinate an outfit, bib number, or indoor/outdoor setting from a cover page or another chapter! "
            "If the top panel and bottom panels show DIFFERENT settings or outfits (an intra-page transition), "
            "explicitly describe each panel's distinct setting, lighting, and outfit in BOTH panel_breakdown and edit_prompt. "
            "Your negative_prompt MUST NEVER contradict what is visible on the page (e.g., never write 'outdoor' or "
            "'bright daylight' on an outdoor beach page, and never write 'indoor' on an indoor office page). "
            "Respond strictly with a single valid JSON object."
        )

        user_prompt = (
            f"Page {page_index + 1} of {total_pages} (0-based page_index={page_index}).\n"
            f"Target style: {target_style}\n"
            f"{f'Casting hint: {style.casting_hint}' if style.casting_hint else ''}\n"
            f"{f'Lighting hint: {style.lighting_hint}' if style.lighting_hint else ''}\n"
            f"Text / Bubble rendering rule: {text_rule}\n"
            f"{ref_note}\n"
            f"{f'Additional director guidance / repair instructions: {extra_guidance.strip()}\n' if extra_guidance.strip() else ''}"
            f"{f'\nBookMemory Context Slice:\n{context_text}\n' if context_text else ''}\n"
            "Think step-by-step inside the JSON fields in this EXACT order before writing edit_prompt:\n"
            "1. `page_role` (cover | frontispiece | chapter_title | story | credits | extra | blank)\n"
            "2. `chapter_id` and primary `scene_id` (matching the active BookMemory slice if applicable)\n"
            "3. `dialogue_read`: list of visible dialogue lines read verbatim from the page\n"
            "4. `panel_breakdown`: one object per visible panel (top-to-bottom, right-to-left) documenting "
            "ACTUAL location, indoor_or_outdoor, ground_material, lighting, exact characters_and_outfits, and action\n"
            "5. `color_decisions`: locked color mapping dict (e.g. {'akira_top': 'warm athletic orange', 'akira_bottoms': 'matte black', 'sand': 'sun-bleached pale gold'})\n"
            "6. `edit_prompt`: detailed concrete English prompt starting with 'Convert this manga page into ...' "
            "describing EACH panel distinctly (especially if there is a scene/outfit transition!), accurate colors "
            "from `color_decisions`, real-world materials, and exact text/bubble handling rule (max 280 words).\n"
            "7. `negative_prompt`: comma-separated artifacts/wrong mediums to avoid (ZERO conflicts with panel_breakdown!).\n\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "page_role": "story",\n'
            '  "chapter_id": "",\n'
            '  "scene_id": "",\n'
            '  "dialogue_read": [],\n'
            '  "panel_breakdown": [\n'
            "    {\n"
            '      "panel_index": 1,\n'
            '      "location": "",\n'
            '      "indoor_or_outdoor": "outdoor",\n'
            '      "ground_material": "",\n'
            '      "lighting": "",\n'
            '      "characters_and_outfits": [],\n'
            '      "action": ""\n'
            "    }\n"
            "  ],\n"
            '  "color_decisions": {},\n'
            '  "scene_summary": "concise 1-2 sentence summary in Chinese",\n'
            '  "characters_present": [],\n'
            '  "edit_prompt": "",\n'
            '  "negative_prompt": ""\n'
            "}"
        )

        uri = encode_image_for_vlm(page_path, max_side=self.max_image_side)
        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": uri}},
                    ],
                },
            ],
            max_tokens=2000,
        )

        edit_prompt = str(raw.get("edit_prompt", "")).strip()
        if not edit_prompt:
            raise ValueError("VLM response did not include a non-empty edit_prompt.")

        role = _coerce_role(raw.get("page_role") or context_slice.page_role)
        panel_breakdown = [
            PanelDetail(
                panel_index=_coerce_int(p.get("panel_index"), i + 1),
                location=str(p.get("location", "")).strip(),
                indoor_or_outdoor=_coerce_env(p.get("indoor_or_outdoor")),  # type: ignore[arg-type]
                ground_material=str(p.get("ground_material", "")).strip(),
                lighting=str(p.get("lighting", "")).strip(),
                characters_and_outfits=[
                    str(x).strip() for x in (p.get("characters_and_outfits") or []) if str(x).strip()
                ],
                action=str(p.get("action", "")).strip(),
            )
            for i, p in enumerate(raw.get("panel_breakdown") or [])
            if isinstance(p, dict)
        ]

        neg_raw = ",".join(
            p.strip() for p in (style.negative_prompt, str(raw.get("negative_prompt", ""))) if p.strip()
        )
        neg_clean = sanitize_negative_prompt(neg_raw, panel_breakdown, page_role=role)

        color_decisions = {
            str(k).strip(): str(v).strip()
            for k, v in (raw.get("color_decisions") or {}).items()
            if str(k).strip() and str(v).strip()
        }

        chapter_id = str(raw.get("chapter_id") or "").strip() or (
            context_slice.chapter.chapter_id if context_slice.chapter else ""
        )
        scene_id = str(raw.get("scene_id") or "").strip() or (
            context_slice.scenes[0].scene_id if context_slice.scenes else ""
        )

        return PagePlan(
            page_role=role,
            page_type=role,
            chapter_id=chapter_id,
            scene_id=scene_id,
            dialogue_read=[
                str(x).strip() for x in (raw.get("dialogue_read") or []) if str(x).strip()
            ],
            panel_breakdown=panel_breakdown,
            color_decisions=color_decisions,
            scene_summary=str(raw.get("scene_summary", "")).strip(),
            characters_present=[
                str(c).strip() for c in (raw.get("characters_present") or []) if str(c).strip()
            ],
            edit_prompt=edit_prompt,
            negative_prompt=neg_clean,
        )
