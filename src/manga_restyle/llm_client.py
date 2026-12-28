"""Local OpenAI-compatible Multimodal LLM (VLM) client."""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import httpx
from PIL import Image
from pydantic import BaseModel, Field

from .config import DEFAULT_LLM_PROBE_URLS, normalize_llm_base_url
from .styles import BubblePolicy, StylePreset, bubble_policy_instruction

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class PagePlan(BaseModel):
    page_type: str = "story"
    scene_summary: str = ""
    characters_present: list[str] = Field(default_factory=list)
    edit_prompt: str
    negative_prompt: str = ""


class SeriesBible(BaseModel):
    title_guess: str = ""
    era_and_setting: str = ""
    color_palette: str = ""
    characters: list[str] = Field(default_factory=list)
    continuity_notes: str = ""

    def to_prompt_text(self) -> str:
        lines: list[str] = []
        if self.era_and_setting:
            lines.append(f"Setting: {self.era_and_setting}")
        if self.color_palette:
            lines.append(f"Color palette: {self.color_palette}")
        if self.characters:
            lines.append("Characters:")
            lines.extend(f"- {c}" for c in self.characters)
        if self.continuity_notes:
            lines.append(f"Continuity: {self.continuity_notes}")
        return "\n".join(lines).strip()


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
            rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)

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
                    active = (
                        self.configured_model
                        if self.configured_model and (not models or self.configured_model in models)
                        else (models[0] if models else self.configured_model)
                    )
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

    async def _chat_json(self, messages: list[dict], max_tokens: int = 1200) -> dict:
        base_url, model_id = await self._resolve_endpoint()
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": self.temperature,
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

    async def build_series_bible(
        self,
        sample_image_paths: list[Path],
        style: StylePreset,
        custom_style: str = "",
        casting_note: str = "",
    ) -> SeriesBible:
        """Analyze up to 3 sample pages to establish visual continuity across a manga."""
        if not sample_image_paths:
            raise ValueError("At least one sample page is required to build a series bible.")

        target_style = custom_style.strip() if style.id == "custom" else style.style_directive
        if style.id != "custom" and custom_style.strip():
            target_style = f"{target_style} Additional style direction: {custom_style.strip()}"

        system_prompt = (
            "You are a visual continuity director preparing a concise production bible "
            "to convert manga pages into a consistent target visual style. "
            "Respond strictly with a single valid JSON object and no extra commentary. "
            "Keep descriptions objective, visual, and focused on stable appearance details "
            "(hair color/style, eye color, approximate age, recurring outfits, props, lighting, palette)."
        )
        user_content: list[dict] = [
            {
                "type": "text",
                "text": (
                    f"Analyze these {len(sample_image_paths)} sample manga pages and define a "
                    f"consistent visual bible for restyling into this target style:\n"
                    f"{target_style}\n"
                    f"{f'Casting guidance: {casting_note or style.casting_hint}' if (casting_note or style.casting_hint) else ''}\n\n"
                    "Return JSON with exactly these keys:\n"
                    "{\n"
                    '  "title_guess": "short title or unknown",\n'
                    '  "era_and_setting": "brief era, location, atmosphere",\n'
                    '  "color_palette": "overall color grade and material palette",\n'
                    '  "characters": ["Character A: concise age/hair/eyes/outfit spec", ...],\n'
                    '  "continuity_notes": "short notes to keep B&W pages consistent across the chapter"\n'
                    "}"
                ),
            }
        ]
        for path in sample_image_paths[:3]:
            uri = encode_image_for_vlm(path, max_side=min(self.max_image_side, 896))
            user_content.append({"type": "image_url", "image_url": {"url": uri}})

        raw = await self._chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=1000,
        )
        return SeriesBible(
            title_guess=str(raw.get("title_guess", "")).strip(),
            era_and_setting=str(raw.get("era_and_setting", "")).strip(),
            color_palette=str(raw.get("color_palette", "")).strip(),
            characters=[str(c).strip() for c in (raw.get("characters") or []) if str(c).strip()],
            continuity_notes=str(raw.get("continuity_notes", "")).strip(),
        )

    async def plan_page_edit(
        self,
        page_path: Path,
        page_index: int,
        total_pages: int,
        style: StylePreset,
        bubble_policy: BubblePolicy,
        custom_style: str = "",
        series_bible_text: str = "",
        prev_summary: str = "",
        has_style_ref: bool = False,
    ) -> PagePlan:
        """Analyze one manga page and write a concrete image-editing prompt for Qwen-Image-2.1."""
        target_style = custom_style.strip() if style.id == "custom" else style.style_directive
        if not target_style:
            raise ValueError("Custom style prompt cannot be empty when using the 'custom' preset.")
        if style.id != "custom" and custom_style.strip():
            target_style = f"{target_style} Additional style direction: {custom_style.strip()}"

        bubble_rule = bubble_policy_instruction(bubble_policy)
        ref_note = (
            "A second reference image (<image2>) is provided to guide character likeness, color palette, "
            "and rendering texture. Explicitly tell the model to match <image2>'s visual style and character consistency."
            if has_style_ref
            else ""
        )

        system_prompt = (
            "You are an expert prompt director for Qwen-Image-2.1 image-to-image manga restyling. "
            "Inspect the input manga page carefully and write a precise, vivid, concrete English editing instruction "
            "that preserves the EXACT panel layout, framing, camera angles, poses, expressions, and composition "
            "while completely converting the visual medium to the requested target style. "
            "Avoid vague buzzwords; describe concrete materials, colors, lighting, skin/hair/cloth textures, and setting details. "
            "Respond strictly with a single valid JSON object."
        )

        user_prompt = (
            f"Page {page_index + 1} of {total_pages}.\n"
            f"Target style: {target_style}\n"
            f"{f'Casting hint: {style.casting_hint}' if style.casting_hint else ''}\n"
            f"{f'Lighting hint: {style.lighting_hint}' if style.lighting_hint else ''}\n"
            f"Speech bubble & text policy: {bubble_rule}\n"
            f"{ref_note}\n"
            f"{f'Series visual bible for consistency:\n{series_bible_text}' if series_bible_text.strip() else ''}\n"
            f"{f'Previous page summary: {prev_summary}' if prev_summary.strip() else ''}\n\n"
            "Return JSON with exactly these keys:\n"
            "{\n"
            '  "page_type": "cover | story | credits | blank",\n'
            '  "scene_summary": "concise 1-2 sentence summary in Chinese or English",\n'
            '  "characters_present": ["brief visual label for each visible character"],\n'
            '  "edit_prompt": "complete English instruction starting with Convert this manga page into ... (max 220 words)",\n'
            '  "negative_prompt": "comma-separated visual artifacts/styles to avoid"\n'
            "}"
        )

        uri = encode_image_for_vlm(page_path, max_side=self.max_image_side)
        raw = await self._chat_json(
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
            max_tokens=1200,
        )

        edit_prompt = str(raw.get("edit_prompt", "")).strip()
        if not edit_prompt:
            raise ValueError("VLM response did not include a non-empty edit_prompt.")

        neg_parts = [p.strip() for p in (style.negative_prompt, str(raw.get("negative_prompt", ""))) if p.strip()]
        # Deduplicate while preserving order
        seen: set[str] = set()
        merged_neg: list[str] = []
        for token in ",".join(neg_parts).split(","):
            t = token.strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                merged_neg.append(t)

        return PagePlan(
            page_type=str(raw.get("page_type", "story")).strip() or "story",
            scene_summary=str(raw.get("scene_summary", "")).strip(),
            characters_present=[
                str(c).strip() for c in (raw.get("characters_present") or []) if str(c).strip()
            ],
            edit_prompt=edit_prompt,
            negative_prompt=", ".join(merged_neg),
        )
