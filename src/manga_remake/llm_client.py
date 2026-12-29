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
    AttributeStatus,
    BookMemory,
    ChapterRecord,
    CharacterProfile,
    ContextSlice,
    Evidence,
    GlossaryEntry,
    LifeStage,
    PageRole,
    PageScanNote,
    PanelActor,
    PanelAudit,
    PanelDefect,
    PanelDetail,
    PersonObservation,
    ReduceWindow,
    SceneRecord,
    sanitize_negative_prompt,
)
from .styles import StylePreset, TextMode, text_mode_prompt_instruction

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_VALID_ROLES = {"cover", "frontispiece", "chapter_title", "story", "credits", "extra", "blank"}
_VALID_ENV = {"outdoor", "indoor", "mixed", "unknown"}
_VALID_TRANSITIONS = {
    "start",
    "continuous_action",
    "same_scene_angle_cut",
    "time_skip",
    "hard_scene_cut",
}
_VALID_SUBJECT_GENDERS = {"female", "male", "mixed", "none", "unknown"}
_VALID_ATTR_STATUS = {"confirmed", "provisional", "unknown", "conflict"}
_VALID_LIFE_STAGES = {
    "child",
    "high_school_student",
    "young_adult",
    "adult",
    "middle_aged",
    "elderly",
    "unknown",
}
_VALID_DEFECT_CODES = {
    "WRONG_CHARACTER",
    "AGE_STAGE_DRIFT",
    "WRONG_ENVIRONMENT",
    "WARDROBE_DRIFT",
    "POSE_OR_PROP_LOSS",
    "TEXT_OVERFLOW",
    "TRANSLATION_ERROR",
    "LAYOUT_ERROR",
    "UNCERTAIN",
}
_TEEN_STAGE_MARKERS = ("high school", "high-school", "teen", "schoolgirl", "schoolboy", "高中", "16", "17", "15", "jk")


_UNCENSORED_MODEL_MARKERS = (
    "heretic",
    "abliterated",
    "uncensored",
    "huihui",
    "dolphin",
    "lorablated",
    "obliterated",
)


def is_uncensored_model_id(model_id: str) -> bool:
    low = (model_id or "").lower()
    return any(tok in low for tok in _UNCENSORED_MODEL_MARKERS)


class VLMTruncatedError(RuntimeError):
    """Raised when VLM output hits finish_reason='length' after retry."""


class VLMContextOverflowError(RuntimeError):
    """Raised when a VLM request exceeds the server's active context window."""


class PagePlan(BaseModel):
    page_role: PageRole = "story"
    page_type: str = "story"
    chapter_id: str = ""
    scene_id: str = ""
    dialogue_read: list[str] = Field(default_factory=list)
    bubble_boxes: list[list[float]] = Field(default_factory=list)
    panel_breakdown: list[PanelDetail] = Field(default_factory=list)
    color_decisions: dict[str, str] = Field(default_factory=dict)
    scene_summary: str = ""
    characters_present: list[str] = Field(default_factory=list)
    edit_prompt: str
    negative_prompt: str = ""


def _coerce_transition(raw_t: Any) -> str:
    t_val = str(raw_t or "start").strip().lower().replace("-", "_").replace(" ", "_")
    if t_val in _VALID_TRANSITIONS:
        return t_val
    if "hard" in t_val or ("scene" in t_val and "cut" in t_val):
        return "hard_scene_cut"
    if "time" in t_val or "skip" in t_val:
        return "time_skip"
    if "angle" in t_val or "same" in t_val:
        return "same_scene_angle_cut"
    if "cont" in t_val or "action" in t_val:
        return "continuous_action"
    return "start"


def _normalize_bubble_boxes(raw_boxes: Any) -> list[list[float]]:
    out: list[list[float]] = []
    if not isinstance(raw_boxes, list):
        return out
    for item in raw_boxes:
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in item)
        except (TypeError, ValueError):
            continue
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
            x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
        x1 = max(0.0, min(1.0, x1))
        y1 = max(0.0, min(1.0, y1))
        x2 = max(0.0, min(1.0, x2))
        y2 = max(0.0, min(1.0, y2))
        if x2 > x1 + 0.01 and y2 > y1 + 0.01:
            out.append([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)])
    return out


def _parse_panel_actors(raw_actors: Any) -> list[PanelActor]:
    actors: list[PanelActor] = []
    for a in raw_actors or []:
        if not isinstance(a, dict):
            continue
        res = str(a.get("resolution") or "unknown").strip().lower()
        if res not in ("confirmed", "provisional", "unknown"):
            res = "unknown"
        actors.append(
            PanelActor(
                char_id=(str(a.get("char_id")).strip() or None) if a.get("char_id") else None,
                resolution=res,  # type: ignore[arg-type]
                evidence_ids=[str(e).strip() for e in (a.get("evidence_ids") or []) if str(e).strip()],
            )
        )
    return actors


def _parse_page_plan_dict(
    raw: dict[str, Any],
    *,
    style: StylePreset,
    text_mode: TextMode,
    context_slice: ContextSlice,
    detected_panels: list[Any] | None = None,
    require_exact_panel_match: bool = False,
) -> PagePlan | None:
    edit_prompt = str(raw.get("edit_prompt", "")).strip()
    if not edit_prompt:
        if require_exact_panel_match:
            return None
        raise ValueError("VLM response did not include a non-empty edit_prompt.")

    role = _coerce_role(raw.get("page_role") or context_slice.page_role)
    raw_panels = [p for p in (raw.get("panel_breakdown") or []) if isinstance(p, dict)]
    panel_breakdown: list[PanelDetail] = []
    if detected_panels and raw_panels:
        expected_by_idx = {int(dp.panel_index): dp for dp in detected_panels}
        by_idx: dict[int, dict[str, Any]] = {}
        for i, p in enumerate(raw_panels):
            default_idx = int(detected_panels[i].panel_index) if i < len(detected_panels) else i + 1
            p_idx = _coerce_int(p.get("panel_index"), default_idx)
            if p_idx in expected_by_idx and p_idx not in by_idx:
                by_idx[p_idx] = p
        for dp in detected_panels:
            p = by_idx.get(int(dp.panel_index))
            if p is None:
                continue
            panel_breakdown.append(
                PanelDetail(
                    panel_index=int(dp.panel_index),
                    scene_id=(str(p.get("scene_id")).strip() or None) if p.get("scene_id") else None,
                    actors=_parse_panel_actors(p.get("actors")),
                    location=str(p.get("location", "")).strip(),
                    indoor_or_outdoor=_coerce_env(p.get("indoor_or_outdoor")),  # type: ignore[arg-type]
                    ground_material=str(p.get("ground_material", "")).strip(),
                    lighting=str(p.get("lighting", "")).strip(),
                    characters_and_outfits=[
                        str(x).strip() for x in (p.get("characters_and_outfits") or []) if str(x).strip()
                    ],
                    characters_in_panel=[
                        str(x).strip() for x in (p.get("characters_in_panel") or []) if str(x).strip()
                    ],
                    subject_gender=_coerce_subject_gender(p.get("subject_gender")),  # type: ignore[arg-type]
                    action=str(p.get("action", "")).strip(),
                    scene_group=str(p.get("scene_group", "")).strip(),
                    transition_from_prev=_coerce_transition(p.get("transition_from_prev")),  # type: ignore[arg-type]
                    continuity_note=str(p.get("continuity_note", "")).strip(),
                    edit_prompt=str(p.get("edit_prompt", "")).strip(),
                    bbox=list(dp.bbox),
                )
            )
    else:
        for i, p in enumerate(raw_panels):
            panel_breakdown.append(
                PanelDetail(
                    panel_index=_coerce_int(p.get("panel_index"), i + 1),
                    scene_id=(str(p.get("scene_id")).strip() or None) if p.get("scene_id") else None,
                    actors=_parse_panel_actors(p.get("actors")),
                    location=str(p.get("location", "")).strip(),
                    indoor_or_outdoor=_coerce_env(p.get("indoor_or_outdoor")),  # type: ignore[arg-type]
                    ground_material=str(p.get("ground_material", "")).strip(),
                    lighting=str(p.get("lighting", "")).strip(),
                    characters_and_outfits=[
                        str(x).strip() for x in (p.get("characters_and_outfits") or []) if str(x).strip()
                    ],
                    characters_in_panel=[
                        str(x).strip() for x in (p.get("characters_in_panel") or []) if str(x).strip()
                    ],
                    subject_gender=_coerce_subject_gender(p.get("subject_gender")),  # type: ignore[arg-type]
                    action=str(p.get("action", "")).strip(),
                    scene_group=str(p.get("scene_group", "")).strip(),
                    transition_from_prev=_coerce_transition(p.get("transition_from_prev")),  # type: ignore[arg-type]
                    continuity_note=str(p.get("continuity_note", "")).strip(),
                    edit_prompt=str(p.get("edit_prompt", "")).strip(),
                    bbox=[],
                )
            )

    if require_exact_panel_match and detected_panels and len(detected_panels) >= 2:
        expected_indices = [int(dp.panel_index) for dp in detected_panels]
        actual_indices = [int(p.panel_index) for p in panel_breakdown]
        if actual_indices != expected_indices or any(not (p.edit_prompt or "").strip() for p in panel_breakdown):
            return None

    has_teen_char = any(
        ch.life_stage == "high_school_student"
        or any(tok in f"{ch.age_and_life_stage} {ch.affiliation_or_role}".lower() for tok in _TEEN_STAGE_MARKERS)
        for ch in context_slice.characters
    )
    all_male_panels = bool(panel_breakdown) and all(p.subject_gender == "male" for p in panel_breakdown)
    anti_aging_neg = (
        ", middle-aged woman, mature older face, aged skin, harsh aging wrinkles, 30s woman"
        if (has_teen_char and not all_male_panels)
        else ""
    )
    sfx_neg = (
        ", tattoo, red tattoo, body paint, skin markings, printed logo, fabric emblem, underwear emblem, "
        "kana, japanese text, chinese text, sound effects, sfx, speech bubble, graphic overlay, motion lines, scissors"
        if text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES
        else ""
    )
    quality_neg = (
        "mutated hands, extra fingers, fused limbs, waxy plastic skin, blurry faces, "
        f"altered body proportions, flattened silhouette, slimmed down physique{anti_aging_neg}{sfx_neg}"
    )
    neg_raw = ",".join(
        p.strip()
        for p in (style.negative_prompt, quality_neg, str(raw.get("negative_prompt", "")))
        if p.strip()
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
        bubble_boxes=_normalize_bubble_boxes(raw.get("bubble_boxes")),
        panel_breakdown=panel_breakdown,
        color_decisions=color_decisions,
        scene_summary=str(raw.get("scene_summary", "")).strip(),
        characters_present=[
            str(c).strip() for c in (raw.get("characters_present") or []) if str(c).strip()
        ],
        edit_prompt=edit_prompt,
        negative_prompt=neg_clean,
    )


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


def _coerce_subject_gender(raw: Any) -> str:
    val = str(raw or "unknown").strip().lower()
    if val in _VALID_SUBJECT_GENDERS:
        return val
    if "mixed" in val or "both" in val or ("male" in val and "female" in val):
        return "mixed"
    if "female" in val or "woman" in val or "girl" in val:
        return "female"
    if "male" in val or "man" in val or "boy" in val:
        return "male"
    if "none" in val or "empty" in val or "object" in val or "scenery" in val:
        return "none"
    return "unknown"


def _coerce_attr_status(raw: Any) -> AttributeStatus:
    val = str(raw or "unknown").strip().lower()
    if val in _VALID_ATTR_STATUS:
        return val  # type: ignore[return-value]
    return "unknown"


def _coerce_life_stage(raw: Any) -> LifeStage:
    val = str(raw or "unknown").strip().lower().replace("-", "_").replace(" ", "_")
    if val in _VALID_LIFE_STAGES:
        return val  # type: ignore[return-value]
    if "high" in val or "teen" in val or "student" in val or "jk" in val:
        return "high_school_student"
    if "middle" in val:
        return "middle_aged"
    if "young" in val:
        return "young_adult"
    if "child" in val or "kid" in val:
        return "child"
    if "elder" in val or "old" in val:
        return "elderly"
    if "adult" in val:
        return "adult"
    return "unknown"


def _coerce_int(raw: Any, default: int = 0) -> int:
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def encode_bytes_for_vlm(img_bytes: bytes, max_side: int = 640, quality: int = 86) -> str:
    """Encode raw image bytes (e.g. a cropped panel PNG) into a resized JPEG data URI."""
    with Image.open(io.BytesIO(img_bytes)) as img:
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


def _normalize_single_system_message(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold any non-leading system messages into messages[0] for strict Jinja chat templates."""
    sys_parts: list[str] = []
    others: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, list):
                text = "\n".join(
                    str(p.get("text", ""))
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ).strip()
            else:
                text = str(content or "").strip()
            if text:
                sys_parts.append(text)
        else:
            others.append(dict(msg))
    if not sys_parts:
        return others
    return [{"role": "system", "content": "\n\n".join(sys_parts)}] + others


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
        if self.configured_base_url:
            low_url = self.configured_base_url.lower()
            is_loopback = "://127.0.0.1" in low_url or "://localhost" in low_url
            if is_loopback:
                candidates = [self.configured_base_url] + [
                    u for u in DEFAULT_LLM_PROBE_URLS if u != self.configured_base_url
                ]
            else:
                candidates = [self.configured_base_url]
        else:
            candidates = list(DEFAULT_LLM_PROBE_URLS)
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
                        preferred = ("heretic", "abliterated", "uncensored", "huihui", "dolphin")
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
                        "is_uncensored": is_uncensored_model_id(active),
                        "error": None if (models or self.configured_model) else "No models listed.",
                    }
                except Exception as exc:
                    errors.append(f"{url}: {exc}")

        return {
            "ok": False,
            "base_url": self.configured_base_url or "",
            "models": [],
            "active_model": "",
            "is_uncensored": False,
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
        """Public wrapper sending a chat completion request and parsing a single JSON object.

        Automatically retries once with an expanded token budget when a thinking-capable
        model hits finish_reason='length'.
        """
        base_url, model_id = await self._resolve_endpoint()
        norm_messages = _normalize_single_system_message(messages)
        cur_max_tokens = int(max_tokens)
        max_retry_cap = 12288
        timeout = httpx.Timeout(float(self.timeout_seconds), connect=10.0)

        for attempt in range(2):
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": norm_messages,
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": cur_max_tokens,
                "stream": False,
                "response_format": {"type": "json_object"},
            }
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
                if resp.status_code in (400, 422):
                    payload.pop("response_format", None)
                    resp = await client.post(
                        f"{base_url}/chat/completions",
                        headers=self._headers(),
                        json=payload,
                    )
                if resp.status_code >= 400:
                    detail = resp.text[:400]
                    d_low = detail.lower()
                    if resp.status_code == 400 and any(
                        tok in d_low for tok in ("exceed_context", "maximum context", "n_ctx", "context length", "too many tokens")
                    ):
                        raise VLMContextOverflowError(f"VLM context overflow (HTTP 400): {detail}")
                    raise RuntimeError(f"VLM chat error (HTTP {resp.status_code}): {detail}")
                data = resp.json()

            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("VLM returned no choices.")
            finish_reason = choices[0].get("finish_reason")
            if finish_reason == "length":
                if attempt == 0 and cur_max_tokens < max_retry_cap:
                    cur_max_tokens = min(max_retry_cap, max(cur_max_tokens * 2, 6144))
                    continue
                raise VLMTruncatedError(
                    f"LLM JSON response truncated at max_tokens={cur_max_tokens} (finish_reason='length')."
                )
            content = choices[0].get("message", {}).get("content", "")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            return parse_llm_json(str(content))

        raise VLMTruncatedError(f"LLM JSON response truncated at max_tokens={cur_max_tokens} (finish_reason='length').")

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
            "messages": _normalize_single_system_message(messages),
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
        chunk_pages: list[tuple[Any, ...]],
        total_pages: int,
        prev_chunk_state: str = "",
        max_side: int = 768,
    ) -> tuple[list[PageScanNote], str]:
        """Map stage: scan a batch of 1-8 manga pages with rolling state from previous chunk.

        Each item in ``chunk_pages`` may be ``(idx, path, fname)`` or
        ``(idx, path, fname, is_color_page)``.
        """
        if not chunk_pages:
            return [], prev_chunk_state

        normalized_chunk: list[tuple[int, Path, str, bool]] = []
        for item in chunk_pages:
            if len(item) >= 4:
                normalized_chunk.append((int(item[0]), Path(item[1]), str(item[2]), bool(item[3])))
            else:
                normalized_chunk.append((int(item[0]), Path(item[1]), str(item[2]), False))

        expected_indices = [idx for idx, _, _, _ in normalized_chunk]
        system_prompt = (
            "You are a forensic manga editor performing an objective, evidence-only inventory of a book or anthology. "
            "Record ONLY visible facts and verbatim dialogue; separate visible people from people merely mentioned in dialogue. "
            "CRITICAL: Full-color covers, anthology covers showing characters from multiple unrelated stories, "
            "table-of-contents pages, and pinup frontispieces MUST be classified as 'cover' or 'frontispiece' — "
            "NEVER as 'story'. Do NOT merge cover outfits or bib numbers onto story pages! "
            "STRICT GENDER NEUTRALITY & MANGA VISUAL GRAMMAR: NEVER infer identity or gender from short hair, slender art, "
            "clothing, occupation, or posture alone! In monochrome Japanese manga, male characters (students, photographers, "
            "otaku, fans) are often drawn slender with eyes shadowed/hidden under bangs, minimalist/no eyelashes, completely flat chest, "
            "and loose crewneck sweatshirt + trousers. Do NOT invent a bust or call a flat-chested character 'female'! "
            "If visual + dialogue evidence is insufficient, return gender_hint='unknown' rather than guessing 'female'! "
            "ENVIRONMENT EVIDENCE RULE: Do NOT misread sports net mesh or wire fencing against bright sky as enclosed indoor tile walls; "
            "distinguish confirmed indoor/outdoor cues objectively. "
            "BRIGHT WELL-LIT INDOOR EXPOSURE RULE: Monochrome manga screentone does NOT mean lights-off darkness! Default ALL ordinary "
            "indoor rooms (school corridors, clubrooms, classrooms, storage/equipment rooms, locker rooms, bedrooms, hotel rooms) to "
            "bright ceiling lights ON or bright natural daylight with clean wall/skin readability — NEVER write 'dim overhead bulb', "
            "'dim interior', 'low-key', or 'deep shadowed corners' unless explicitly night outdoors or blackout. "
            "HOWEVER, on OFFICIAL COLOR PAGES (marked [OFFICIAL COLOR PAGE]), you MUST extract EVERY visible "
            "character's EXACT official color palette (PURE COLORS & TRIM ONLY — e.g. 'vivid orange with pale gray trim', "
            "NEVER garment cut names like 'halter singlet' or 'long tank'!) into `color_palette_observations` — "
            "labeling which story/character each observation belongs to so anthology stories stay strictly separated! "
            "Respond strictly with a single valid JSON object."
        )

        page_list_desc = "\n".join(
            f"- Image {pos + 1}: page_index={idx} (human page #{idx + 1}/{total_pages}, filename={fname})"
            + (" [OFFICIAL COLOR PAGE — EXTRACT EXACT PALETTE]" if is_color else " [monochrome]")
            for pos, (idx, _p, fname, is_color) in enumerate(normalized_chunk)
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
                    "7. `visible_outfits`: exact clothing CUT, hairstyle, and objective visible anatomy ONLY. Only note bust/curves on figures where female bust anatomy is UNAMBIGUOUSLY drawn; for flat-chested characters explicitly write 'flat chest' and NEVER invent a bust! Leave gender as 'unknown' if ambiguous.\n"
                    "8. `visible_environment`: exact location, indoor vs outdoor ('outdoor | indoor | mixed | unknown'), and ground/background materials based on visual + plot cues (e.g. transparent volleyball net mesh/wire fencing against bright sky is NOT an enclosed indoor tile wall; record ambiguity if unclear).\n"
                    "9. `beat_summary`: concise 1-2 sentence plot/action summary.\n"
                    "10. `color_palette_observations`: REQUIRED on [OFFICIAL COLOR PAGE] pages (empty list on monochrome pages). List exact official colors per story/character, e.g. 'Cracked Crystal / Akira Kase: hair=jet black short crop, eyes=dark brown, skin=sun-kissed tan, beach volleyball top=<exact primary color + trim>, briefs=<exact color>, blazer=<exact color>, ribbon=<exact color>'. NEVER merge colors across two different stories!\n"
                    "11. `person_observations`: structured list of actually visible people (one entry per distinct visible figure on this page, NOT people merely mentioned in dialogue): `observation_id`, `visible_traits`, `clothing`, `action`, `identity_hint`, `gender_hint` ('male' | 'female' | 'unknown').\n"
                    "12. `evidence`: short objective visual/dialogue quotes backing key observations (`evidence_id`, `source`: 'visual'|'dialogue', `observation`, `quote`).\n\n"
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
                    '      "beat_summary": "",\n'
                    '      "color_palette_observations": [],\n'
                    '      "person_observations": [\n'
                    '        {"observation_id": "p0_a", "visible_traits": [], "clothing": [], "action": "", "identity_hint": "", "gender_hint": "unknown"}\n'
                    "      ],\n"
                    '      "evidence": [\n'
                    '        {"evidence_id": "ev_p0_1", "source": "visual", "observation": "", "quote": ""}\n'
                    '      ]\n'
                    "    }\n"
                    "  ],\n"
                    '  "chunk_state_summary": "concise <=120 word rolling state: active chapter, current scene, characters seen, and exact boundary facts for the next chunk"\n'
                    "}"
                ),
            }
        ]

        for idx, path, fname, is_color in normalized_chunk:
            uri = encode_image_for_vlm(path, max_side=max_side, quality=84)
            color_tag = ", OFFICIAL COLOR PAGE" if is_color else ""
            user_content.append(
                {"type": "text", "text": f"[Image for page_index={idx}, file={fname}{color_tag}]"}
            )
            user_content.append({"type": "image_url", "image_url": {"url": uri}})

        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=6144,
            temperature=0.2,
        )

        raw_pages = raw.get("pages") or []
        notes_by_idx: dict[int, PageScanNote] = {}
        expected_set = set(expected_indices)

        color_flag_by_idx = {idx: is_color for idx, _, _, is_color in normalized_chunk}

        for pos, item in enumerate(raw_pages):
            if not isinstance(item, dict):
                continue
            r_idx = item.get("page_index")
            if r_idx is None:
                raise ValueError(f"scan_pages_chunk response missing page_index at item {pos}.")
            cand = _coerce_int(r_idx, -999)
            if cand in expected_set:
                mapped_idx = cand
            else:
                raise ValueError(
                    f"scan_pages_chunk returned unexpected page_index={cand}; expected {sorted(expected_set)}."
                )
            if mapped_idx in notes_by_idx:
                raise ValueError(
                    f"scan_pages_chunk returned duplicate page_index={mapped_idx}."
                )

            raw_pobs = [
                PersonObservation(
                    observation_id=str(po.get("observation_id") or f"p{mapped_idx}_{i}").strip(),
                    panel_index=_coerce_int(po.get("panel_index"), 0) or None,
                    visible_traits=[str(t).strip() for t in (po.get("visible_traits") or []) if str(t).strip()],
                    clothing=[str(c).strip() for c in (po.get("clothing") or []) if str(c).strip()],
                    action=str(po.get("action", "")).strip(),
                    identity_hint=str(po.get("identity_hint", "")).strip(),
                    gender_hint=_coerce_subject_gender(po.get("gender_hint")) if _coerce_subject_gender(po.get("gender_hint")) in ("male", "female", "unknown") else "unknown",  # type: ignore[arg-type]
                    evidence_ids=[str(e).strip() for e in (po.get("evidence_ids") or []) if str(e).strip()],
                )
                for i, po in enumerate(item.get("person_observations") or [])
                if isinstance(po, dict)
            ]
            raw_evs = [
                Evidence(
                    evidence_id=str(ev.get("evidence_id") or f"ev_{mapped_idx}_{i}").strip(),
                    page_index=mapped_idx,
                    panel_index=_coerce_int(ev.get("panel_index"), 0) or None,
                    source=(
                        str(ev.get("source") or "visual").strip().lower()
                        if str(ev.get("source") or "visual").strip().lower() in ("visual", "dialogue", "manual")
                        else "visual"
                    ),  # type: ignore[arg-type]
                    observation=str(ev.get("observation", "")).strip(),
                    quote=str(ev.get("quote", "")).strip(),
                )
                for i, ev in enumerate(item.get("evidence") or [])
                if isinstance(ev, dict)
            ]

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
                is_color_page=color_flag_by_idx.get(mapped_idx, False),
                color_palette_observations=[
                    str(x).strip()
                    for x in (item.get("color_palette_observations") or [])
                    if str(x).strip()
                ][:12],
                person_observations=raw_pobs,
                evidence=raw_evs,
                scan_level="deep",
            )

        missing = [idx for idx in expected_indices if idx not in notes_by_idx]
        if missing:
            raise ValueError(
                f"scan_pages_chunk omitted requested page_index(es): {missing} (received {sorted(notes_by_idx)})."
            )
        notes = [notes_by_idx[idx] for idx in expected_indices]
        summary = str(raw.get("chunk_state_summary", "")).strip() or prev_chunk_state
        return notes, summary

    async def scan_pages_compact(
        self,
        chunk_pages: list[tuple[Any, ...]],
        total_pages: int,
        prev_chunk_state: str = "",
        max_side: int = 768,
    ) -> tuple[list[PageScanNote], str]:
        """Fast compact Map scan for monochrome pages (4-8 pages per call, ~100-180 output tokens/page)."""
        if not chunk_pages:
            return [], prev_chunk_state

        normalized: list[tuple[int, Path, str, bool]] = []
        for item in chunk_pages:
            if len(item) >= 4:
                normalized.append((int(item[0]), Path(item[1]), str(item[2]), bool(item[3])))
            else:
                normalized.append((int(item[0]), Path(item[1]), str(item[2]), False))

        expected_indices = [idx for idx, _, _, _ in normalized]
        page_desc = "\n".join(
            f"- page i={idx} (#{idx + 1}/{total_pages}, {fname})"
            for idx, _p, fname, _c in normalized
        )
        state_block = f"Prev state: {prev_chunk_state.strip()}\n\n" if prev_chunk_state.strip() else ""

        system_prompt = (
            "You are a concise forensic manga archivist scanning a batch of pages. "
            "Record ONLY visible facts and verbatim short dialogue quotes. "
            "Keep covers/frontispieces/TOC strictly distinct from story pages. "
            "NEVER guess gender='female' from short hair or slender art; use 'unknown' if ambiguous "
            "(flat-chested shadowed-eye fan/blackmailer = 'male' or 'unknown'). "
            "Mark `flags` whenever a page needs deep inspection: "
            "'identity', 'gender', 'boundary', 'transition', 'palette'. "
            "Respond strictly with ONE compact JSON object."
        )
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"{state_block}Scan these {len(normalized)} pages in order:\n{page_desc}\n\n"
                    "Return compact JSON:\n"
                    "{\n"
                    '  "pages": [\n'
                    "    {\n"
                    '      "i": 0,\n'
                    '      "role": "cover|frontispiece|chapter_title|story|credits|extra|blank",\n'
                    '      "chapter": "short story title if known",\n'
                    '      "scenes": ["outdoor_beach", "indoor_office"],\n'
                    '      "cut": "none|page|intra_page",\n'
                    '      "beat": "<=20 words summary",\n'
                    '      "people": [["id", "traits", "outfit", "name_or_role", "male|female|unknown"]],\n'
                    '      "quotes": ["<=3 short verbatim quotes (school/name/age/plot clues)"],\n'
                    '      "flags": ["identity|gender|boundary|transition|palette"]\n'
                    "    }\n"
                    "  ],\n"
                    '  "state": "<=60 words rolling state"\n'
                    "}"
                ),
            }
        ]
        for idx, path, fname, _is_color in normalized:
            uri = encode_image_for_vlm(path, max_side=max_side, quality=80)
            user_content.append({"type": "text", "text": f"[i={idx}, file={fname}]"})
            user_content.append({"type": "image_url", "image_url": {"url": uri}})

        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=4096,
            temperature=0.2,
        )

        notes_by_idx: dict[int, PageScanNote] = {}
        expected_set = set(expected_indices)
        color_by_idx = {idx: is_c for idx, _, _, is_c in normalized}

        for pos, item in enumerate(raw.get("pages") or []):
            if not isinstance(item, dict):
                continue
            r_idx = item.get("i", item.get("page_index"))
            if r_idx is None:
                raise ValueError(f"scan_pages_compact missing page index 'i' at item {pos}.")
            cand = _coerce_int(r_idx, -999)
            if cand not in expected_set:
                raise ValueError(f"scan_pages_compact unexpected i={cand}; expected {sorted(expected_set)}.")
            if cand in notes_by_idx:
                raise ValueError(f"scan_pages_compact duplicate i={cand}.")

            scenes = [str(s).strip() for s in (item.get("scenes") or []) if str(s).strip()]
            cut_val = str(item.get("cut") or "none").strip().lower()
            flags = [str(f).strip().lower() for f in (item.get("flags") or []) if str(f).strip()]
            if cut_val in ("page", "intra_page") and "transition" not in flags:
                flags.append("transition")

            pobs: list[PersonObservation] = []
            outfits: list[str] = []
            for p_pos, pe in enumerate(item.get("people") or []):
                if isinstance(pe, list) and pe:
                    pid = str(pe[0] if len(pe) > 0 else f"p{cand}_{p_pos}").strip() or f"p{cand}_{p_pos}"
                    traits = str(pe[1]).strip() if len(pe) > 1 else ""
                    outfit = str(pe[2]).strip() if len(pe) > 2 else ""
                    id_hint = str(pe[3]).strip() if len(pe) > 3 else ""
                    g_raw = str(pe[4]).strip().lower() if len(pe) > 4 else "unknown"
                    g_val = g_raw if g_raw in ("male", "female", "unknown") else "unknown"
                    if outfit:
                        outfits.append(f"{id_hint or pid}: {outfit}")
                    pobs.append(
                        PersonObservation(
                            observation_id=pid,
                            visible_traits=[traits] if traits else [],
                            clothing=[outfit] if outfit else [],
                            identity_hint=id_hint,
                            gender_hint=g_val,  # type: ignore[arg-type]
                        )
                    )

            quotes = [str(q).strip() for q in (item.get("quotes") or []) if str(q).strip()][:5]
            evs = [
                Evidence(
                    evidence_id=f"ev_c{cand}_{qi}",
                    page_index=cand,
                    source="dialogue",
                    observation="compact_quote",
                    quote=q,
                )
                for qi, q in enumerate(quotes)
            ]

            notes_by_idx[cand] = PageScanNote(
                page_index=cand,
                page_role=_coerce_role(item.get("role", item.get("page_role"))),
                chapter_hint=str(item.get("chapter", "")).strip(),
                scene_hint=" -> ".join(scenes),
                is_scene_transition=cut_val in ("page", "intra_page") or len(scenes) >= 2,
                dialogue_snippets=quotes,
                visible_outfits=outfits[:6],
                visible_environment=scenes[0] if scenes else "",
                beat_summary=str(item.get("beat", "")).strip(),
                is_color_page=color_by_idx.get(cand, False),
                person_observations=pobs,
                evidence=evs,
                scan_level="compact",
                scene_segments=scenes,
                review_flags=sorted(set(flags)),
            )

        missing = [idx for idx in expected_indices if idx not in notes_by_idx]
        if missing:
            raise ValueError(f"scan_pages_compact omitted i={missing} (received {sorted(notes_by_idx)}).")
        summary = str(raw.get("state", "")).strip() or prev_chunk_state
        return [notes_by_idx[idx] for idx in expected_indices], summary

    async def reduce_memory_window(
        self,
        page_notes: list[PageScanNote],
        *,
        core_start: int,
        core_end: int,
        boundary_context: str = "",
        manual_notes: str = "",
        target_languages: list[str] | None = None,
    ) -> ReduceWindow:
        """Bounded window Reduce: synthesize chapters/scenes/characters/glossary ONLY for [core_start, core_end]."""
        langs = target_languages or ["zh-CN", "en"]
        payload = [n.model_dump(exclude_none=True) for n in sorted(page_notes, key=lambda x: x.page_index)]
        system_prompt = (
            "You are a narrative & visual continuity architect performing a BOUNDED WINDOW REDUCE. "
            f"You receive notes covering pages including read-only neighbors, but you MUST emit authoritative "
            f"records ONLY for CORE pages [{core_start}..{core_end}] (0-based inclusive). "
            "RULES:\n"
            "1. Keep non-story pages (cover, frontispiece, chapter_title, credits, extra) OUTSIDE story scenes.\n"
            "2. Separate anthology stories into distinct chapters; NEVER merge two unrelated stories.\n"
            "3. Assign every character ONLY their active chapter_ids in this window; extract exact official colors "
            "from color_palette_observations (PURE colors/trim only, never garment cut names!).\n"
            "4. Entity resolution: separate school/org vs personal name (e.g. '西澤高的加瀨晶' -> school='西澤高', char='加瀨晶 / Akira Kase'); "
            "keep high-school age/life_stage accurate and flag ambiguous/shadowed-eye male characters honestly (`gender_status`).\n"
            "5. If a page contains an intra-page transition (e.g. beach -> office), emit TWO SceneRecords covering that page.\n"
            f"6. Emit up to 12 concise glossary entries with translations for: {', '.join(langs)}.\n"
            "7. Respond strictly with ONE valid JSON object."
        )
        user_text = (
            f"CORE RANGE (0-based inclusive): [{core_start}, {core_end}]\n"
            f"{f'Previous window boundary summary: {boundary_context}\n' if boundary_context.strip() else ''}"
            f"{f'User override notes: {manual_notes.strip()}\n' if manual_notes.strip() else ''}"
            f"Window page notes ({len(payload)} pages):\n{json.dumps(payload, ensure_ascii=False)}\n\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "book_title": "",\n'
            '  "source_language": "zh-CN | zh-TW | ja | en | ko | mixed",\n'
            '  "is_anthology": false,\n'
            '  "chapters": [{"chapter_id": "ch1", "title": "", "start_page": 0, "end_page": 0, "genre_and_tone": "", "summary": "", "setting_summary": ""}],\n'
            '  "scenes": [{"scene_id": "s1", "chapter_id": "ch1", "start_page": 0, "end_page": 0, "location": "", "indoor_or_outdoor": "outdoor|indoor|mixed|unknown", "ground_and_props": "", "lighting_and_atmosphere": "", "wardrobe_rules": "", "evidence_ids": [], "summary": ""}],\n'
            '  "characters": [{"char_id": "", "canonical_name": "", "aliases": [], "chapter_ids": ["ch1"], "gender_and_pronouns": "", "gender_status": "confirmed|provisional|unknown|conflict", "life_stage": "child|high_school_student|young_adult|adult|middle_aged|elderly|unknown", "age_and_life_stage": "", "age_min": null, "age_max": null, "affiliation_or_role": "", "evidence_quotes": [], "evidence_ids": [], "speech_style": "", "appearance": "", "canonical_palette": {}, "wardrobe_by_scene": {}}],\n'
            '  "glossary": [{"source_term": "", "category": "character|place|org|term|other", "chapter_ids": [], "translations": {}, "notes": ""}],\n'
            '  "tail_summary": "<=80 words boundary state for the next window"\n'
            "}"
        )
        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            max_tokens=8192,
            temperature=0.2,
        )

        win_id = f"w_{core_start}_{core_end}"
        chapters = [
            ChapterRecord(
                chapter_id=str(c.get("chapter_id") or f"ch{i + 1}").strip(),
                title=str(c.get("title", "")).strip() or f"Chapter {i + 1}",
                start_page=max(core_start, _coerce_int(c.get("start_page"), core_start)),
                end_page=min(core_end, max(core_start, _coerce_int(c.get("end_page"), core_end))),
                genre_and_tone=str(c.get("genre_and_tone", "")).strip(),
                summary=str(c.get("summary", "")).strip(),
                setting_summary=str(c.get("setting_summary", "")).strip(),
            )
            for i, c in enumerate(raw.get("chapters") or [])
            if isinstance(c, dict)
            and _coerce_int(c.get("end_page"), core_end) >= core_start
            and _coerce_int(c.get("start_page"), core_start) <= core_end
        ]
        scenes = [
            SceneRecord(
                scene_id=str(s.get("scene_id") or f"s{i + 1}").strip(),
                chapter_id=str(s.get("chapter_id", "")).strip(),
                start_page=max(core_start, _coerce_int(s.get("start_page"), core_start)),
                end_page=min(core_end, max(core_start, _coerce_int(s.get("end_page"), core_end))),
                location=str(s.get("location", "")).strip(),
                indoor_or_outdoor=_coerce_env(s.get("indoor_or_outdoor")),  # type: ignore[arg-type]
                ground_and_props=str(s.get("ground_and_props", "")).strip(),
                lighting_and_atmosphere=str(s.get("lighting_and_atmosphere", "")).strip(),
                wardrobe_rules=str(s.get("wardrobe_rules", "")).strip(),
                evidence_ids=[str(e).strip() for e in (s.get("evidence_ids") or []) if str(e).strip()],
                summary=str(s.get("summary", "")).strip(),
            )
            for i, s in enumerate(raw.get("scenes") or [])
            if isinstance(s, dict)
            and _coerce_int(s.get("end_page"), core_end) >= core_start
            and _coerce_int(s.get("start_page"), core_start) <= core_end
        ]
        characters = [
            CharacterProfile(
                char_id=str(ch.get("char_id") or f"char_{i + 1}").strip(),
                canonical_name=str(ch.get("canonical_name", "")).strip() or f"Character {i + 1}",
                aliases=[str(a).strip() for a in (ch.get("aliases") or []) if str(a).strip()],
                chapter_ids=[str(cid).strip() for cid in (ch.get("chapter_ids") or []) if str(cid).strip()],
                gender_and_pronouns=str(ch.get("gender_and_pronouns", "")).strip(),
                gender_status=_coerce_attr_status(ch.get("gender_status")),
                life_stage=_coerce_life_stage(ch.get("life_stage") or ch.get("age_and_life_stage")),
                age_and_life_stage=str(ch.get("age_and_life_stage", "")).strip(),
                age_min=_coerce_int(ch.get("age_min"), 0) or None,
                age_max=_coerce_int(ch.get("age_max"), 0) or None,
                affiliation_or_role=str(ch.get("affiliation_or_role", "")).strip(),
                evidence_quotes=[str(q).strip() for q in (ch.get("evidence_quotes") or []) if str(q).strip()][:8],
                evidence_ids=[str(e).strip() for e in (ch.get("evidence_ids") or []) if str(e).strip()][:12],
                speech_style=str(ch.get("speech_style", "")).strip(),
                appearance=str(ch.get("appearance", "")).strip(),
                canonical_palette={
                    str(k).strip(): str(v).strip()
                    for k, v in (ch.get("canonical_palette") or {}).items()
                    if str(k).strip() and str(v).strip()
                },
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
            src_t = str(g.get("source_term", "")).strip()
            if not src_t:
                continue
            cat = str(g.get("category", "term")).strip().lower()
            if cat not in ("character", "place", "org", "term", "other"):
                cat = "term"
            glossary.append(
                GlossaryEntry(
                    source_term=src_t,
                    category=cat,  # type: ignore[arg-type]
                    chapter_ids=[str(cid).strip() for cid in (g.get("chapter_ids") or []) if str(cid).strip()],
                    translations={
                        str(k).strip(): str(v).strip()
                        for k, v in (g.get("translations") or {}).items()
                        if str(k).strip() and str(v).strip()
                    },
                    notes=str(g.get("notes", "")).strip(),
                )
            )
        return ReduceWindow(
            window_id=win_id,
            core_start=core_start,
            core_end=core_end,
            book_title=str(raw.get("book_title", "")).strip(),
            source_language=str(raw.get("source_language", "")).strip(),
            is_anthology=bool(raw.get("is_anthology", False)),
            chapters=chapters,
            scenes=scenes,
            characters=characters,
            glossary=glossary,
            tail_summary=str(raw.get("tail_summary", "")).strip(),
        )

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
            "4. Keep physical `appearance` strictly separate from `wardrobe_by_scene` (keyed by `scene_id`) and `canonical_palette` (official colors). Record exact drawn physique/body proportions objectively in `appearance` (bust/chest volume, waist-to-hip ratio, hip/thigh fullness, shoulder width, muscular definition, posture) — NEVER euphemize distinctive curves or musculature to 'average build'.\n"
            "4b. Aggregate ALL `color_palette_observations` from official color pages (`is_color_page=true`) into each matching character's `canonical_palette` dict (keys like `hair`, `eyes`, `skin`, `beach_top`, `beach_bottoms`, `blazer`, `ribbon`). Record PURE COLORS & TRIM ONLY (e.g. 'vivid orange with pale gray neckband and hem trim') — NEVER write garment cut names like 'halter singlet', 'long tank', or 'one-piece' into `canonical_palette` because individual story panels may have different cuts (e.g. midriff-baring crop)! Match strictly by story/character — NEVER borrow a color from another story in an anthology, and NEVER invent monochrome 'grey' if an official color page reveals the real color!\n"
            "4c. ENTITY RESOLUTION & AGE DEDUCTION RULE: Carefully parse school/org names vs personal names from dialogue (e.g. '西澤高的加瀨晶' means school='西澤高 / Nishizawa High' + student='加瀨晶 / Akira Kase' — NEVER fuse them into '西澤晶' or split her into two characters!). Deduce EVERY character's `age_and_life_stage`, `affiliation_or_role`, and `evidence_quotes` strictly from dialogue/uniform/grade clues (e.g. '升上二年级', '同学', school blazer -> '16-17yo Japanese high school 2nd-year student (youthful teenage face, NOT adult/middle-aged)'). NEVER label a high-school student as 'early 20s' or 'adult woman'!\n"
            "4d. CROSS-PAGE GENDER & CAST AUDIT: Cross-check characters appearing across consecutive pages of the same indoor/dialogue scene using `person_observations`, `visible_traits`, clothing, and dialogue role. In monochrome Japanese manga, a slender short-haired character with shadowed/hidden eyes under bangs, flat chest, no eyelashes, boxy crewneck sweatshirt/trousers, or acting as a fan/photographer/blackmailer demanding 'fan service' is typically MALE — mark `gender_status='confirmed' | 'provisional' | 'unknown' | 'conflict'` honestly! Unify recurring characters as ONE profile instead of inventing a duplicate phantom character from a single-page misread!\n"
            "4e. STRUCTURED LIFE STAGE: Populate `life_stage` ('child | high_school_student | young_adult | adult | middle_aged | elderly | unknown') plus optional `age_min`/`age_max` ONLY when backed by evidence.\n"
            "5. PLOT-DRIVEN PHYSICAL WORLD REASONING RULE: Infer every scene's indoor/outdoor lighting and background materials from the STORY PREMISE and physical common sense (e.g. beach volleyball is ALWAYS an outdoor sunlit white-sand sport; square/diamond grids behind players are translucent volleyball net mesh or wire fencing against bright sky — NEVER dark indoor bathroom/pool tile walls!). If a single page contains an intra-page scene transition (e.g. outdoor beach volleyball top -> indoor office school uniform bottom), create TWO SceneRecords whose page ranges both include that page.\n"
            "6. Build a clean multilingual `glossary` (proper nouns, school names, character names, coaches, sports/terms) "
            f"with translations for: {', '.join(langs)}.\n"
            "CONCISE JSON RULE: Keep every summary/description concise (<= 25 words), include at most 12 core glossary entries, "
            "and omit anonymous background extras/crowd members.\n"
            "Respond strictly with a single valid JSON object."
        )

        user_text = (
            f"Per-page scan notes ({len(notes_payload)} pages, 0-based page_index):\n"
            f"{json.dumps(notes_payload, ensure_ascii=False)}\n"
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
            '      "gender_status": "confirmed | provisional | unknown | conflict",\n'
            '      "life_stage": "high_school_student",\n'
            '      "age_and_life_stage": "16-17yo Japanese high school 2nd-year student (youthful teenage face, NOT mature/middle-aged)",\n'
            '      "age_min": 16,\n'
            '      "age_max": 17,\n'
            '      "affiliation_or_role": "Nishizawa High School beach volleyball player",\n'
            '      "evidence_quotes": ["西澤高的加瀨晶", "升上二年級的時候"],\n'
            '      "speech_style": "athletic, composed, slightly guarded",\n'
            '      "appearance": "short cropped dark hair, dark sharp eyes, exact physique proportions (bust/chest volume, waist-to-hip ratio, hip/thigh fullness, shoulder width, muscular definition — physical traits ONLY, never average build)",\n'
            '      "canonical_palette": {\n'
            '        "hair": "jet black",\n'
            '        "eyes": "dark brown",\n'
            '        "skin": "warm sun-kissed tan",\n'
            '        "beach_top": "exact color from official color page",\n'
            '        "beach_bottoms": "exact color from official color page"\n'
            '      },\n'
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
            max_tokens=8192,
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
                gender_status=_coerce_attr_status(ch.get("gender_status")),
                life_stage=_coerce_life_stage(ch.get("life_stage") or ch.get("age_and_life_stage")),
                age_and_life_stage=str(ch.get("age_and_life_stage", "")).strip(),
                age_min=_coerce_int(ch.get("age_min"), 0) or None,
                age_max=_coerce_int(ch.get("age_max"), 0) or None,
                affiliation_or_role=str(ch.get("affiliation_or_role", "")).strip(),
                evidence_quotes=[
                    str(q).strip() for q in (ch.get("evidence_quotes") or []) if str(q).strip()
                ][:6],
                speech_style=str(ch.get("speech_style", "")).strip(),
                appearance=str(ch.get("appearance", "")).strip(),
                canonical_palette={
                    str(k).strip(): str(v).strip()
                    for k, v in (ch.get("canonical_palette") or {}).items()
                    if str(k).strip() and str(v).strip()
                },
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
        detected_panels: list[Any] | None = None,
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
            "You are a precision film-translation director writing 1:1 PIXEL-LOCKED edit prompts for NoctQ_V4. "
            "THIS IS NOT CREATIVE REWRITING — IT IS FAITHFUL 1:1 RE-RENDERING OF <image1>. "
            "When numbered panel crop images ([Panel 1 Crop], [Panel 2 Crop], ...) are provided, "
            "`panel_breakdown[i]` MUST describe ONLY `[Panel i+1 Crop]` pixel-by-pixel in EXACT order! "
            "NEVER reorder panels, NEVER borrow characters/outfits/settings from another panel!\n"
            "PLOT-DRIVEN PHYSICAL WORLD REASONING: Reason about every panel's setting from the chapter plot & physical common sense "
            "BEFORE interpreting linework! Beach volleyball is ALWAYS bright sunlit outdoor white-sand court — square/diamond grids "
            "behind players are translucent volleyball net mesh or wire fencing against bright sky/sand, NEVER dark indoor pool/bathroom tile walls! "
            "Every panel belonging to the same `scene_group` MUST share consistent outdoor/indoor daylight exposure and color temperature.\n"
            "CHARACTER AGE & IDENTITY LOCK: Always read `Age/Stage (STRICT)` and `Affiliation/Role` from `BookMemory`. "
            "When a character is a high school student, explicitly describe them as a youthful 16-17yo Japanese high school student "
            "with fresh teenage facial structure — NEVER write 'early 20s', 'adult woman', or render a middle-aged face!\n"
            "INDEPENDENT PANEL GENDER & CAST AUDIT: For EVERY attached [Panel k Crop], independently verify WHO is actually drawn (`actors`: exact `char_id` from BookMemory `[char_id=...]` + `resolution`: 'confirmed|provisional|unknown', plus readable `characters_in_panel`) "
            "and their biological gender (`subject_gender`: 'male' | 'female' | 'mixed' | 'none' | 'unknown'). "
            "In monochrome Japanese manga, hidden/shadowed eyes under bangs + flat chest + loose sweatshirt/trousers + no eyelashes + fan/photographer/blackmailer role = MALE, even if a noisy `BookMemory` guessed 'female'! "
            "When `BookMemory` contradicts the panel's drawn anatomy, OVERRIDE `BookMemory` and explicitly write masculine descriptors "
            "('young Japanese man / teenage high school boy, flat chest, masculine jaw and brow, NOT female') in that panel's `edit_prompt`!\n"
            "PANEL CONTINUITY & TRANSITIONS: For each panel, assign `scene_group` (e.g. 'outdoor_beach_court' vs 'indoor_clubroom'), "
            "`transition_from_prev` (start | continuous_action | same_scene_angle_cut | time_skip | hard_scene_cut), and `continuity_note` "
            "BEFORE writing `edit_prompt`. Panels linked by `continuous_action` or `same_scene_angle_cut` MUST keep identical lighting/exposure/location; "
            "panels marked `hard_scene_cut` or `time_skip` explicitly state the new location, lighting, and outfit change.\n"
            "CONCISE 1:1 EDIT PROMPT RULE (60-115 words per panel): Every panel `edit_prompt` MUST open with: "
            "'Faithfully re-render <image1> 1:1 as a cinematic live-action 35mm movie still. Keep the EXACT camera angle/tilt, "
            "character positions, poses, limb/hand placement, facial expression, gaze direction, hairstyle, clothing cut "
            "(e.g. midriff-baring crop vs full top), and background geometry of <image1> unchanged — replace ONLY "
            "black-and-white manga ink/screentones with photorealistic film photography.' "
            "Then state ONLY the missing monochrome-to-photo facts: (1) true lighting & real materials (distinguish net mesh vs wall), "
            "(2) PURE COLORS/TRIM from `BookMemory.Official Color Palette` (NEVER override the drawn garment cut or change a "
            "midriff-baring crop into a long singlet!), (3) exact gender/age/hair length/serious-vs-smiling expression/facing direction "
            "of the person(s) ACTUALLY drawn (never draw an off-screen person mentioned in dialogue!), "
            "(4) exact drawn body silhouette/proportions without slimming or flattening, and (5) keep key foreground props "
            "(airborne volleyball, spectators behind railing, foreground skirt edge) while removing speech bubbles/text/speed lines. "
            "SFX & ONOMATOPOEIA ERASURE RULE: Whenever floating Japanese/Chinese hand-drawn sound effects (e.g. する, ぴく, パチン, "
            "diamond SFX boxes, tremble marks) overlap bare skin, clothing, or hands, explicitly instruct clean erasure into bare "
            "unmarked skin, plain solid fabric, or empty hands — NEVER describe SFX ink strokes as tattoos, red marks, fabric emblems, or held tools like scissors! "
            "BRIGHT WELL-LIT INDOOR EXPOSURE RULE: Monochrome screentone does NOT mean lights-off darkness! Default ALL ordinary indoor rooms "
            "(school corridors, clubrooms, classrooms, storage/equipment rooms, locker rooms, bedrooms, hotel rooms) to bright ceiling lights ON "
            "or bright natural daylight unless explicitly night outdoors or blackout; NEVER write 'dim overhead bulb', 'dim interior', 'low-key', "
            "or 'deep shadowed corners' for ordinary indoor scenes! "
            "STRICT ANATOMY INTEGRITY RULE: Preserve complete, naturally connected limbs, hands, and feet strictly faithful to <image1>. "
            "NEVER write 'flat chest' for busty characters or contradict <image1>'s drawn anatomy/proportions! "
            "CLOTHING / NUDITY STRICT FIDELITY RULE: Inspect <image1> directly for EVERY panel — NEVER strip clothes off a clothed character "
            "(NEVER inherit 'nude' or 'undressed' from previous pages' rolling context when <image1> shows shirts, blazers, skirts, underwear, or sportswear!) "
            "and NEVER invent clothing over bare skin. "
            "Your negative_prompt MUST NEVER contradict what is visible on the page. "
            "Respond strictly with a single valid JSON object."
        )

        panel_layout_hint = ""
        panel_crop_parts: list[dict[str, Any]] = []
        if detected_panels:
            from .panels import crop_panel

            lines = [
                f"- Panel {dp.panel_index} (array index {i}): norm_bbox={dp.norm_bbox} -> matches [Panel {i + 1} Crop] image below!"
                for i, dp in enumerate(detected_panels)
            ]
            panel_layout_hint = (
                f"\nDetected Panel Crops ({len(detected_panels)} panels — each rendered SEPARATELY at 1024px!):\n"
                + "\n".join(lines)
                + "\nCRITICAL: `panel_breakdown` MUST contain EXACTLY "
                f"{len(detected_panels)} entries in this EXACT index order (0..{len(detected_panels) - 1}). "
                "Inspect each attached [Panel k Crop] image independently for exact pose, expression, gender, hair, "
                "clothing cut, background (net mesh vs wall), and props!\n"
            )
            for i, dp in enumerate(detected_panels):
                crop_bytes = crop_panel(page_path, dp)
                crop_uri = encode_bytes_for_vlm(crop_bytes, max_side=640, quality=86)
                panel_crop_parts.append(
                    {
                        "type": "text",
                        "text": f"[Panel {i + 1} Crop — EXACT <image1> for panel_breakdown[{i}] / panel_index={dp.panel_index}]",
                    }
                )
                panel_crop_parts.append({"type": "image_url", "image_url": {"url": crop_uri}})

        user_prompt = (
            f"Page {page_index + 1} of {total_pages} (0-based page_index={page_index}).\n"
            f"Target style: {target_style}\n"
            f"{f'Casting hint: {style.casting_hint}' if style.casting_hint else ''}\n"
            f"{f'Lighting hint: {style.lighting_hint}' if style.lighting_hint else ''}\n"
            f"Text / Bubble rendering rule: {text_rule}\n"
            f"{ref_note}\n"
            f"{panel_layout_hint}"
            f"{f'Additional director guidance / repair instructions: {extra_guidance.strip()}\n' if extra_guidance.strip() else ''}"
            f"{f'\nBookMemory Context Slice:\n{context_text}\n' if context_text else ''}\n"
            "Think step-by-step inside the JSON fields in this EXACT order before writing edit_prompt:\n"
            "1. `page_role` (cover | frontispiece | chapter_title | story | credits | extra | blank)\n"
            "2. `chapter_id` and primary `scene_id` (matching the active BookMemory slice if applicable)\n"
            "3. `dialogue_read`: list of visible dialogue lines read verbatim from the page\n"
            "4. `panel_breakdown`: EXACTLY one object per detected panel crop in the EXACT attached order (DO NOT REORDER!). "
            "For each panel FIRST decide `scene_group`, `transition_from_prev` (`start | continuous_action | same_scene_angle_cut | time_skip | hard_scene_cut`), "
            "and `continuity_note` from story logic; THEN write a CONCISE 60-115 word 1:1 `edit_prompt` starting with 'Faithfully re-render <image1> 1:1 as ...' "
            "— enforce exact character age (e.g. 16-17yo high school girl, NOT adult/middle-aged!), plot-grounded outdoor/indoor lighting (net mesh vs tile wall!), "
            "do NOT turn serious expressions into smiles, do NOT omit foreground arms/props/spectators, and do NOT change the drawn garment cut! "
            "Explicitly erase any floating SFX calligraphy/diamond boxes/tremble marks back into clean unmarked skin, plain fabric, or empty hands (never tattoos, logos, or scissors).\n"
            "5. `color_decisions`: locked PURE color mapping dict inheriting from BookMemory's `Official Color Palette` "
            "(NEVER leave garments as 'grey' when an official color page gives the true color, and omit garment cut names!)\n"
            "6. `edit_prompt`: concise 1:1 full-page fallback prompt (80-160 words) describing each panel accurately.\n"
            "7. `negative_prompt`: comma-separated artifacts/wrong mediums to avoid (include mutated hands, extra fingers, fused limbs, waxy plastic skin, blurry faces, altered body proportions, flattened silhouette, slimmed down physique, smiling when serious, changed pose; ZERO conflicts with panel_breakdown!).\n\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "page_role": "story",\n'
            '  "chapter_id": "",\n'
            '  "scene_id": "",\n'
            '  "dialogue_read": [],\n'
            '  "bubble_boxes": [[0.10, 0.05, 0.22, 0.18]],\n'
            '  "panel_breakdown": [\n'
            "    {\n"
            '      "panel_index": 1,\n'
            '      "scene_id": "exact scene_id from BookMemory if applicable",\n'
            '      "actors": [{"char_id": "exact char_id from BookMemory", "resolution": "confirmed | provisional | unknown"}],\n'
            '      "location": "",\n'
            '      "indoor_or_outdoor": "outdoor",\n'
            '      "ground_material": "",\n'
            '      "lighting": "",\n'
            '      "characters_and_outfits": [],\n'
            '      "characters_in_panel": ["canonical name or role of character(s) ACTUALLY drawn in this panel only"],\n'
            '      "subject_gender": "female | male | mixed | none | unknown",\n'
            '      "action": "",\n'
            '      "scene_group": "outdoor_beach_court",\n'
            '      "transition_from_prev": "start | continuous_action | same_scene_angle_cut | time_skip | hard_scene_cut",\n'
            '      "continuity_note": "1 sentence explaining spatial/action link or hard cut from previous panel",\n'
            '      "edit_prompt": "Faithfully re-render <image1> 1:1 as ..."\n'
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
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": user_prompt},
            {"type": "text", "text": "[Full Page Overview — for reading order and dialogue context]"},
            {"type": "image_url", "image_url": {"url": uri}},
            *panel_crop_parts,
        ]
        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
            max_tokens=6144,
        )

        plan = _parse_page_plan_dict(
            raw,
            style=style,
            text_mode=text_mode,
            context_slice=context_slice,
            detected_panels=detected_panels,
            require_exact_panel_match=False,
        )
        assert plan is not None
        return plan

    async def plan_pages_batch(
        self,
        batch_items: list[dict[str, Any]],
        *,
        total_pages: int,
        style: StylePreset,
        text_mode: TextMode,
        custom_style: str = "",
        has_style_ref: bool = False,
        target_language: str = "",
        extra_guidance: str = "",
        max_side: int | None = None,
    ) -> dict[int, PagePlan]:
        """Plan 2-4 full manga pages in a single VLM call using shared compact BookMemory context."""
        if not batch_items:
            return {}
        target_style = custom_style.strip() if style.id == "custom" else style.style_directive
        if not target_style:
            raise ValueError("Custom style prompt cannot be empty when using the 'custom' preset.")
        if style.id != "custom" and custom_style.strip():
            target_style = f"{target_style} Additional style direction: {custom_style.strip()}"

        text_rule = text_mode_prompt_instruction(text_mode)
        img_side = max_side or min(self.max_image_side, 1024)

        # Deduplicate BookMemory context lines across pages in this batch to stay compact.
        shared_ctx_lines: list[str] = []
        seen_ctx: set[str] = set()
        for item in batch_items:
            sl: ContextSlice = item["context_slice"]
            for ln in sl.to_prompt_text(target_language).splitlines():
                key = ln.strip()
                if key and key not in seen_ctx:
                    seen_ctx.add(key)
                    shared_ctx_lines.append(ln)
        shared_ctx = "\n".join(shared_ctx_lines[:120])

        page_specs: list[str] = []
        user_content: list[dict[str, Any]] = []
        by_page_idx: dict[int, dict[str, Any]] = {}
        for item in batch_items:
            idx = int(item["page_index"])
            by_page_idx[idx] = item
            dps = item.get("detected_panels") or []
            if dps:
                p_lines = ", ".join(f"P{dp.panel_index}:{dp.norm_bbox}" for dp in dps)
                page_specs.append(f"- page_index={idx} (#{idx + 1}/{total_pages}): {len(dps)} panels [{p_lines}]")
            else:
                page_specs.append(f"- page_index={idx} (#{idx + 1}/{total_pages}): full-page (0-1 panel)")

        ref_note = (
            "Scene reference anchors (<image2>) may be attached at render time ONLY for matching framing; "
            "each panel edit_prompt MUST preserve 100% of its own <image1> framing/pose/composition."
            if has_style_ref
            else ""
        )
        system_prompt = (
            "You are a precision film-translation director generating 1:1 PIXEL-LOCKED remake plans for a BATCH "
            "of consecutive manga pages in ONE call. Keep continuity across pages in the batch! "
            "CRITICAL: For every page that lists N panels [P1:[...], ...], `panel_breakdown` MUST have EXACTLY N "
            "entries with matching `panel_index` (1..N) and non-empty `edit_prompt` starting with "
            "'Faithfully re-render <image1> 1:1 as ...'. "
            "Infer outdoor/indoor lighting from plot & common sense (beach volleyball = sunlit outdoor sand + translucent net mesh, NOT indoor tile walls). "
            "Verify every panel's biological gender & high-school age independently (shadowed-eye flat-chest fan/blackmailer = MALE, NOT female!). "
            "Explicitly erase floating SFX calligraphy/diamond boxes into clean bare skin, plain fabric, or empty hands (never scissors/tattoos/emblems). "
            "BRIGHT WELL-LIT INDOOR EXPOSURE RULE: Default ALL ordinary indoor rooms (corridors, clubrooms, storage rooms, locker rooms, bedrooms, hotel rooms) to bright ceiling lights ON or bright daylight — NEVER write 'dim overhead bulb', 'dim interior', 'low-key', or 'deep shadowed corners' unless explicitly night outdoors or blackout! "
            "STRICT ANATOMY INTEGRITY RULE: Preserve complete intact limbs/hands/feet faithful to <image1>; NEVER write 'flat chest' for busty characters or contradict drawn anatomy! "
            "CLOTHING / NUDITY STRICT FIDELITY RULE: Inspect <image1> directly for EVERY panel — NEVER strip clothes off a clothed character "
            "(NEVER inherit 'nude' or 'undressed' from previous pages' rolling context when <image1> shows shirts, blazers, skirts, underwear, or sportswear!) "
            "and NEVER invent clothing over bare skin. "
            "Include normalized `bubble_boxes` [[x1,y1,x2,y2], ...] (0..1) giving rough speech-bubble locations only (do NOT invent OCR text!). "
            "FORBID phrases like 'manga layout' or 'comic layout' in `edit_prompt` — always open full-page `edit_prompt` with "
            "'Convert <image1> 1:1 into authentic cinematic 35mm live-action movie stills (completely replace all 2D manga line art and drawn faces with real human actors): ...' "
            "Keep each panel `edit_prompt` concise (40-75 words) so the whole batch JSON fits cleanly. "
            "Respond strictly with ONE valid JSON object."
        )

        header = (
            f"Batch of {len(batch_items)} manga pages (0-based page_index):\n"
            + "\n".join(page_specs)
            + f"\n\nTarget style: {target_style}\n"
            + f"{f'Casting hint: {style.casting_hint}\n' if style.casting_hint else ''}"
            + f"{f'Lighting hint: {style.lighting_hint}\n' if style.lighting_hint else ''}"
            + f"Text / Bubble rule: {text_rule}\n"
            + f"{ref_note}\n"
            + (f"Extra guidance: {extra_guidance.strip()}\n" if extra_guidance.strip() else "")
            + (f"\nShared BookMemory Context:\n{shared_ctx}\n" if shared_ctx else "")
            + "\nReturn JSON with exact top-level key `pages`:\n"
            "{\n"
            '  "pages": [\n'
            "    {\n"
            '      "page_index": 2,\n'
            '      "page_role": "story",\n'
            '      "chapter_id": "",\n'
            '      "scene_id": "",\n'
            '      "dialogue_read": [],\n'
            '      "bubble_boxes": [[0.10, 0.05, 0.22, 0.18]],\n'
            '      "panel_breakdown": [\n'
            "        {\n"
            '          "panel_index": 1,\n'
            '          "scene_id": "",\n'
            '          "actors": [{"char_id": "", "resolution": "confirmed | provisional | unknown"}],\n'
            '          "location": "",\n'
            '          "indoor_or_outdoor": "outdoor | indoor | mixed | unknown",\n'
            '          "ground_material": "",\n'
            '          "lighting": "",\n'
            '          "characters_and_outfits": [],\n'
            '          "characters_in_panel": [],\n'
            '          "subject_gender": "female | male | mixed | none | unknown",\n'
            '          "action": "",\n'
            '          "scene_group": "",\n'
            '          "transition_from_prev": "start | continuous_action | same_scene_angle_cut | time_skip | hard_scene_cut",\n'
            '          "continuity_note": "",\n'
            '          "edit_prompt": "Faithfully re-render <image1> 1:1 as ..."\n'
            "        }\n"
            "      ],\n"
            '      "color_decisions": {},\n'
            '      "scene_summary": "concise Chinese summary",\n'
            '      "characters_present": [],\n'
            '      "edit_prompt": "concise full-page fallback prompt",\n'
            '      "negative_prompt": ""\n'
            "    }\n"
            "  ]\n"
            "}"
        )
        user_content.append({"type": "text", "text": header})
        for item in batch_items:
            idx = int(item["page_index"])
            p_path = Path(item["page_path"])
            uri = encode_image_for_vlm(p_path, max_side=img_side, quality=84)
            user_content.append(
                {"type": "text", "text": f"[Full Page Image for page_index={idx}, file={p_path.name}]"}
            )
            user_content.append({"type": "image_url", "image_url": {"url": uri}})

        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=8192,
            temperature=0.2,
        )

        out: dict[int, PagePlan] = {}
        for item_raw in raw.get("pages") or []:
            if not isinstance(item_raw, dict) or item_raw.get("page_index") is None:
                continue
            p_idx = _coerce_int(item_raw.get("page_index"), -999)
            meta = by_page_idx.get(p_idx)
            if meta is None or p_idx in out:
                continue
            plan = _parse_page_plan_dict(
                item_raw,
                style=style,
                text_mode=text_mode,
                context_slice=meta["context_slice"],
                detected_panels=meta.get("detected_panels") or None,
                require_exact_panel_match=True,
            )
            if plan is not None:
                out[p_idx] = plan
        return out

    async def critique_panel(
        self,
        source_crop: bytes,
        rendered_crop: bytes,
        expected_facts: dict[str, Any],
        panel_index: int = 1,
    ) -> PanelAudit:
        """Post-render visual audit comparing source manga crop vs rendered crop against expected facts."""
        src_uri = encode_bytes_for_vlm(source_crop, max_side=640, quality=86)
        ren_uri = encode_bytes_for_vlm(rendered_crop, max_side=640, quality=88)
        system_prompt = (
            "You are a strict visual QA critic for manga-to-film adaptation. Compare the SOURCE manga panel "
            "against the RENDERED panel and the expected structured facts. Report ONLY concrete visible defects: "
            "WRONG_CHARACTER (wrong gender, face, or identity swap — especially male drawn as female or vice versa!), "
            "AGE_STAGE_DRIFT (teenager drawn middle-aged or wrong age), WRONG_ENVIRONMENT (outdoor beach drawn indoor or vice versa), "
            "WARDROBE_DRIFT (wrong garment cut or major color mismatch), POSE_OR_PROP_LOSS (missing key prop/wrong pose), "
            "LAYOUT_ERROR (severe crop/distortion), or UNCERTAIN. Respond strictly with one JSON object."
        )
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Expected facts for panel_index={panel_index}:\n"
                    f"{json.dumps(expected_facts, ensure_ascii=False)}\n\n"
                    "Return JSON with exact keys:\n"
                    "{\n"
                    f'  "panel_index": {panel_index},\n'
                    '  "verdict": "pass | fail | uncertain",\n'
                    '  "summary": "1 concise sentence",\n'
                    '  "defects": [\n'
                    '    {"code": "WRONG_CHARACTER", "severity": "major", "observation": "", "evidence_ids": []}\n'
                    "  ]\n"
                    "}"
                ),
            },
            {"type": "text", "text": "[SOURCE Manga Panel Crop]"},
            {"type": "image_url", "image_url": {"url": src_uri}},
            {"type": "text", "text": "[RENDERED Output Panel Crop]"},
            {"type": "image_url", "image_url": {"url": ren_uri}},
        ]
        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=2400,
            temperature=0.1,
        )
        verdict = str(raw.get("verdict") or "uncertain").strip().lower()
        if verdict not in ("pass", "fail", "uncertain"):
            verdict = "uncertain"
        defects: list[PanelDefect] = []
        for d in raw.get("defects") or []:
            if not isinstance(d, dict):
                continue
            code = str(d.get("code") or "UNCERTAIN").strip().upper()
            if code not in _VALID_DEFECT_CODES:
                code = "UNCERTAIN"
            sev = str(d.get("severity") or "major").strip().lower()
            if sev not in ("minor", "major", "critical"):
                sev = "major"
            defects.append(
                PanelDefect(
                    code=code,  # type: ignore[arg-type]
                    severity=sev,  # type: ignore[arg-type]
                    observation=str(d.get("observation", "")).strip(),
                    evidence_ids=[str(e).strip() for e in (d.get("evidence_ids") or []) if str(e).strip()],
                )
            )
        return PanelAudit(
            panel_index=panel_index,
            verdict=verdict,  # type: ignore[arg-type]
            defects=defects,
            summary=str(raw.get("summary", "")).strip(),
        )
