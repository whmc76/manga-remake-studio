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
_VALID_ROLES = {
    "cover",
    "frontispiece",
    "chapter_title",
    "story",
    "afterword",
    "credits",
    "colophon",
    "advertisement",
    "extra",
    "blank",
    "unknown",
}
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
    "STYLE_DRIFT_CARTOON",
    "ANATOMY_DEFECT",
    "EXPOSURE_DARK",
    "PLAN_HALLUCINATION",
    "TEXT_OVERFLOW",
    "TEXT_MISSING",
    "TRANSLATION_ERROR",
    "COMPOSITE_ERROR",
    "LAYOUT_ERROR",
    "UNCERTAIN",
}
_VALID_DEFECT_ORIGINS = {
    "layout",
    "memory",
    "plan",
    "render",
    "composite",
    "typeset",
    "uncertain",
}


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
    proposed_page_role: str = ""
    classification_dispute: str = ""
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
    from .text_regions import box_iou, normalize_bbox_shared

    out: list[list[float]] = []
    if not isinstance(raw_boxes, list):
        return out
    for item in raw_boxes:
        norm = normalize_bbox_shared(item, min_w=0.012, min_h=0.012, max_area=0.35)
        if norm is not None and not any(box_iou(norm, prev) >= 0.85 for prev in out):
            out.append(norm)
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

    # Do NOT derive panel negatives from the whole chapter's cast (prevents cross-character contamination).
    overlay_neg = (
        ", floating speech bubble, dialogue text, sound effect calligraphy"
        if text_mode != TextMode.PRESERVE_ORIGINAL_BUBBLES
        else ""
    )
    quality_neg = (
        "mutated hands, extra fingers, fused limbs, blurry faces, "
        f"altered body proportions{overlay_neg}"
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
    raw_role_str = str(raw.get("page_role") or "").strip()
    proposed_role = _coerce_role(raw_role_str) if raw_role_str else ""
    dispute = str(raw.get("classification_dispute") or "").strip()
    # Keep authoritative context_slice page_role / chapter_id unless unset.
    eff_role = context_slice.page_role or role
    if eff_role in ("cover", "frontispiece", "chapter_title", "credits", "extra", "blank"):
        chapter_id = ""
        scene_id = ""
    else:
        chapter_id = (
            context_slice.chapter.chapter_id
            if context_slice.chapter
            else str(raw.get("chapter_id") or "").strip()
        )
        scene_id = str(raw.get("scene_id") or "").strip() or (
            context_slice.scenes[0].scene_id if context_slice.scenes else ""
        )

    return PagePlan(
        page_role=eff_role,
        page_type=eff_role,
        proposed_page_role=proposed_role if (proposed_role and proposed_role != eff_role) else "",
        classification_dispute=dispute,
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
    val = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not val:
        return "unknown"
    if val in _VALID_ROLES:
        return val  # type: ignore[return-value]
    if "cover" in val or "jacket" in val:
        return "cover"
    if "front" in val or "pinup" in val or "color_page" in val:
        return "frontispiece"
    if "title" in val or "toc" in val or "contents" in val:
        return "chapter_title"
    if "afterword" in val or "後記" in val or "后记" in val:
        return "afterword"
    if "colophon" in val or "版权" in val or "版權" in val or "奥付" in val:
        return "colophon"
    if "credit" in val:
        return "credits"
    if val in ("ad", "advert", "advertisement", "promo") or "公告" in val or "広告" in val:
        return "advertisement"
    if "blank" in val:
        return "blank"
    if "extra" in val or "bonus" in val or "omake" in val:
        return "extra"
    if val == "story":
        return "story"
    return "unknown"


def _coerce_env(raw: Any) -> str:
    val = str(raw or "unknown").strip().lower()
    if val in _VALID_ENV:
        return val
    has_out = bool(re.search(r"\b(?:outdoor|outdoors|exterior)\b|室外|屋外|戸外", val))
    has_in = bool(re.search(r"\b(?:indoor|indoors|interior)\b|室内|屋内", val))
    if has_out and has_in:
        return "mixed"
    if has_out:
        return "outdoor"
    if has_in:
        return "indoor"
    return "unknown"


def _coerce_subject_gender(raw: Any) -> str:
    val = str(raw or "unknown").strip().lower()
    if val in _VALID_SUBJECT_GENDERS:
        return val
    has_mixed = bool(re.search(r"\b(?:mixed|both)\b", val))
    has_female = bool(re.search(r"\b(?:female|woman|girl)\b|女", val))
    has_male = bool(re.search(r"\b(?:male|man|boy)\b|男", val))
    if has_mixed or (has_female and has_male):
        return "mixed"
    if has_female:
        return "female"
    if has_male:
        return "male"
    if re.search(r"\b(?:none|empty|object|scenery)\b", val):
        return "none"
    return "unknown"


def _coerce_attr_status(raw: Any) -> AttributeStatus:
    val = str(raw or "unknown").strip().lower()
    if val in _VALID_ATTR_STATUS:
        return val  # type: ignore[return-value]
    return "unknown"


def _coerce_life_stage(raw: Any) -> LifeStage:
    raw_norm = str(raw or "unknown").strip().lower().replace("-", "_").replace(" ", "_")
    if raw_norm in _VALID_LIFE_STAGES:
        return raw_norm  # type: ignore[return-value]
    val = re.sub(r"[-_]+", " ", str(raw or "unknown").strip().lower())
    if re.search(r"\b(?:university|college|undergrad|undergraduate)\b|大学|大學", val):
        return "young_adult"
    if re.search(r"\b(?:high school|highschool|teen|teenager|schoolgirl|schoolboy)\b|高中|高校", val):
        return "high_school_student"
    if re.search(r"\b(?:middle aged|middleage)\b|中年", val):
        return "middle_aged"
    if re.search(r"\b(?:young adult|twenties|early 20s)\b|青年", val):
        return "young_adult"
    if re.search(r"\b(?:child|kid|elementary|grade school)\b|儿童|兒童|小学", val):
        return "child"
    if re.search(r"\b(?:elderly|senior|old man|old woman)\b|老年|老人", val):
        return "elderly"
    if re.search(r"\badult\b|成人|成年", val):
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
        """Verify LLM VRAM release before handing the GPU to ComfyUI batch rendering."""
        info = await self.probe()
        if not info["ok"]:
            return False
        base_url: str = info["base_url"]
        model_id: str = info["active_model"]
        if ":30500" in base_url:
            root = base_url.removesuffix("/v1")
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                    resp = await client.get(f"{root}/gpu/status")
                    if resp.status_code != 200:
                        return False
                    data = resp.json()
                    for item in data.get("active") or []:
                        if isinstance(item, dict) and item.get("internal", False):
                            return False
                    return True
            except Exception:
                return False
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
        # Generic remote/unverified OpenAI endpoint: cannot confirm local GPU VRAM release.
        return False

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
            "You are a forensic manga archivist performing an objective, evidence-only inventory. "
            "Record ONLY visible facts and verbatim dialogue; separate visible people from people merely mentioned. "
            "CRITICAL: Separate school/organization/team names from character names ('School X's Person Y' is ONE person, NOT two). "
            "Treat floating katakana/hiragana/symbols/burst diamonds near skin strictly as SFX (NEVER as tattoos or body marks). "
            "Distinguish dark computer/phone screens with icons/filenames from bright white walls or photo boards. "
            "Classify covers, frontispieces, chapter titles, afterwords, credits, colophons, ads, and extras strictly as non-story roles. "
            "Never guess gender, age, or identity without direct visual or dialogue evidence; flag contradictions instead of forcing 'female' or 'male'. "
            "On pages marked [COLOR PAGE], record observed colors and trim per visible subject/story inside "
            "`color_palette_observations` without inventing unshown garments or merging separate stories. "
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
                    "4. `scene_hint`: concise scene tag (note intra-page transitions if present).\n"
                    "5. `is_scene_transition`: true if location, time, or outfit changes mid-page or from previous page.\n"
                    "6. `dialogue_snippets`: verbatim dialogue lines read from speech regions (max 10 items).\n"
                    "7. `visible_outfits`: objective visible clothing, hairstyle, and anatomy only; leave unknown if unclear.\n"
                    "8. `visible_environment`: visible location, indoor/outdoor/mixed/unknown, materials, and lighting.\n"
                    "9. `beat_summary`: concise 1-2 sentence plot/action summary.\n"
                    "10. `color_palette_observations`: on [COLOR PAGE] pages only, record pure colors/trim per story/subject.\n"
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
            "Keep non-story roles (cover, frontispiece, chapter_title, credits, extra, blank) distinct from story pages. "
            "Use 'unknown' whenever gender, age, or identity is not directly evidenced. "
            "Mark `flags` when deeper inspection is warranted: 'identity', 'gender', 'boundary', 'transition', 'palette'. "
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
                    '      "scenes": ["scene_tag"],\n'
                    '      "cut": "none|page|intra_page",\n'
                    '      "beat": "<=20 words summary",\n'
                    '      "people": [["id", "traits", "outfit", "name_or_role", "male|female|unknown"]],\n'
                    '      "quotes": ["<=3 short verbatim quotes"],\n'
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
            f"You receive notes including read-only neighbors, and must emit authoritative records ONLY "
            f"for CORE pages [{core_start}..{core_end}] (0-based inclusive). "
            "RULES:\n"
            "1. Keep non-story pages (cover, frontispiece, chapter_title, credits, extra, blank) outside story scenes.\n"
            "2. Separate distinct stories in an anthology into separate chapters.\n"
            "3. Assign every character only active `chapter_ids`; NEVER emit CharacterProfile entries for off-screen names merely mentioned in dialogue without a drawn appearance; copy only evidenced pure color/trim observations "
            "into `canonical_palette` without inventing unshown garments.\n"
            "4. Keep organization/affiliation names separate from personal names; mark ambiguous gender/life_stage honestly as 'unknown' or 'conflict'.\n"
            "5. If a page contains an intra-page location change, emit separate SceneRecords covering that page.\n"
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
            "You are a narrative & visual continuity architect building a chapter-isolated BookMemory JSON "
            "from per-page scan notes. "
            "RULES:\n"
            "1. Keep non-story pages (cover, frontispiece, chapter_title, credits, extra, blank) outside story scenes.\n"
            "2. Separate distinct anthology stories into distinct chapters with exact 0-based [start_page, end_page] bounds.\n"
            "3. Assign each character only `chapter_ids` where they actually appear in story pages; NEVER emit CharacterProfile entries for off-screen names merely mentioned in dialogue without a drawn appearance.\n"
            "4. Keep intrinsic physical `appearance` separate from `wardrobe_by_scene` (keyed by `scene_id`) and `canonical_palette` (color evidence only).\n"
            "5. Separate organizations/affiliations from personal names; populate `life_stage`, `gender_status`, `age_min`/`age_max` only when backed by evidence (use 'unknown' or 'conflict' otherwise).\n"
            "6. If a single page spans multiple distinct locations, emit a SceneRecord for each.\n"
            f"7. Emit up to 12 concise glossary entries with translations for: {', '.join(langs)}.\n"
            "Respond strictly with ONE valid JSON object."
        )

        user_text = (
            f"Per-page scan notes ({len(notes_payload)} pages, 0-based page_index):\n"
            f"{json.dumps(notes_payload, ensure_ascii=False)}\n"
            f"{f'\nExisting user notes:\n{manual_notes}' if manual_notes.strip() else ''}\n\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "book_title": "",\n'
            '  "source_language": "zh-CN | zh-TW | ja | en | ko | mixed",\n'
            '  "is_anthology": false,\n'
            '  "chapters": [{"chapter_id": "ch1", "title": "", "start_page": 0, "end_page": 0, "genre_and_tone": "", "summary": "", "setting_summary": ""}],\n'
            '  "scenes": [{"scene_id": "ch1_s1", "chapter_id": "ch1", "start_page": 0, "end_page": 0, "location": "", "indoor_or_outdoor": "outdoor|indoor|mixed|unknown", "ground_and_props": "", "lighting_and_atmosphere": "", "wardrobe_rules": "", "summary": ""}],\n'
            '  "characters": [{"char_id": "char_1", "canonical_name": "", "aliases": [], "chapter_ids": ["ch1"], "gender_and_pronouns": "", "gender_status": "confirmed|provisional|unknown|conflict", "life_stage": "child|high_school_student|young_adult|adult|middle_aged|elderly|unknown", "age_and_life_stage": "", "age_min": null, "age_max": null, "affiliation_or_role": "", "evidence_quotes": [], "speech_style": "", "appearance": "", "canonical_palette": {}, "wardrobe_by_scene": {}}],\n'
            '  "glossary": [{"source_term": "", "category": "character|place|org|term|other", "translations": {}, "notes": ""}]\n'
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

    async def inspect_panel_crop_visuals(
        self,
        crop_bytes: bytes,
        panel_index: int,
        *,
        total_panels: int,
    ) -> dict[str, Any]:
        """Unbiased single-crop visual grounding pass with ZERO BookMemory names or scene guesses."""
        crop_uri = encode_bytes_for_vlm(crop_bytes, max_side=768, quality=88)
        sys_msg = (
            "Describe ONLY what is visibly drawn in this single manga panel crop. "
            "You have no prior story context — do NOT invent names or rooms. "
            "Judge drawn gender from jaw, neck, shoulders, chest, build, and clothing (never from bangs/hair length alone). "
            "Distinguish foreground back-view figures from midground/background seated or standing figures. "
            "Transcribe readable dialogue, signs, or sport/venue keywords into `visible_text`. "
            "Set `is_screen_or_photo` true if the image depicts a monitor, phone screen, or displayed photograph. "
            "Return strictly ONE JSON object."
        )
        usr_msg = (
            f"Panel {panel_index} of {total_panels}. Return JSON:\n"
            "{\n"
            f'  "panel_index": {panel_index},\n'
            '  "subjects": [{"position": "foreground|midground|background|left|right", "pose": "", "drawn_gender": "male|female|unknown", "hair_and_face": "", "outfit": ""}],\n'
            '  "setting_cues": "",\n'
            '  "visible_text": [],\n'
            '  "is_screen_or_photo": false\n'
            "}"
        )
        raw = await self.chat_json(
            [
                {"role": "system", "content": sys_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": usr_msg},
                        {"type": "image_url", "image_url": {"url": crop_uri}},
                    ],
                },
            ],
            max_tokens=480,
            temperature=0.1,
        )
        if not isinstance(raw, dict):
            return {"panel_index": panel_index, "subjects": [], "setting_cues": "", "visible_text": [], "is_screen_or_photo": False}
        raw["panel_index"] = panel_index
        return raw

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
        crop_grounding: bool | None = None,
    ) -> PagePlan:
        """Analyze one manga page with chapter-isolated rolling context and write a grounded edit prompt."""
        import os

        style_desc = custom_style.strip() if style.id == "custom" else style.description
        if not style_desc:
            raise ValueError("Custom style prompt cannot be empty when using the 'custom' preset.")
        if style.id != "custom" and custom_style.strip():
            style_desc = f"{style_desc} Additional direction: {custom_style.strip()}"

        text_rule = text_mode_prompt_instruction(text_mode)
        context_text = context_slice.to_prompt_text(target_language)
        ref_note = (
            "An explicit <image2> style/character reference image is attached for consistency."
            if has_style_ref
            else "NO <image2> reference image is attached — NEVER mention <image2> in any edit_prompt."
        )

        system_prompt = (
            "Observe each numbered source region independently.\n"
            "Record only visible subjects, spatial relationships, actions, clothing state, props, "
            "environment, and lighting directly depicted in <image1>. Preserve ambiguity ('unknown').\n"
            "Use the supplied registry only to resolve supported identities and missing color evidence; "
            "never introduce objects, rooms, clothing changes, or people from memory when not drawn.\n"
            "Return only the supplied panel_index values and permitted registry IDs (use null for unresolved actors).\n"
            "Do not alter page_role or chapter_id owned by the registry; put disagreements in classification_dispute.\n"
            "Respond strictly with a single valid JSON object."
        )

        panel_layout_hint = ""
        panel_crop_parts: list[dict[str, Any]] = []
        crop_visual_facts: list[dict[str, Any]] = []
        do_ground = (
            bool(crop_grounding)
            if crop_grounding is not None
            else (os.environ.get("MANGA_REMAKE_SKIP_GPU_LEASE") != "1")
        )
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
                f"{len(detected_panels)} entries in this EXACT index order (0..{len(detected_panels) - 1}).\n"
            )
            for i, dp in enumerate(detected_panels):
                crop_bytes = crop_panel(page_path, dp)
                if do_ground and len(detected_panels) >= 2:
                    try:
                        fact = await self.inspect_panel_crop_visuals(
                            crop_bytes,
                            int(dp.panel_index),
                            total_panels=len(detected_panels),
                        )
                        crop_visual_facts.append(fact)
                    except Exception:
                        pass
                crop_uri = encode_bytes_for_vlm(crop_bytes, max_side=640, quality=86)
                panel_crop_parts.append(
                    {
                        "type": "text",
                        "text": f"[Panel {i + 1} Crop — EXACT <image1> for panel_breakdown[{i}] / panel_index={dp.panel_index}]",
                    }
                )
                panel_crop_parts.append({"type": "image_url", "image_url": {"url": crop_uri}})

        visual_facts_block = (
            "\n[Per-Crop Unbiased Visual Facts — AUTHORITATIVE OVER REGISTRY GUESSES]\n"
            + json.dumps(crop_visual_facts, ensure_ascii=False)
            + "\n"
            if crop_visual_facts
            else ""
        )

        user_prompt = (
            f"Page {page_index + 1} of {total_pages} (0-based page_index={page_index}, authoritative_role={context_slice.page_role}).\n"
            f"Target style: {style.name_en} ({style.id}) — {style_desc}\n"
            f"Text / Overlay policy: {text_rule}\n"
            f"{ref_note}\n"
            f"{panel_layout_hint}"
            f"{visual_facts_block}"
            f"{f'Director guidance / repair instructions: {extra_guidance.strip()}\n' if extra_guidance.strip() else ''}"
            f"{f'\nRegistry & Context Slice:\n{context_text}\n' if context_text else ''}\n"
            "Rules (think visually FIRST before binding character IDs):\n"
            "1. Keep `page_role`, `chapter_id` matching the authoritative registry (use `classification_dispute` if you disagree).\n"
            "2. List visible `dialogue_read` and separate individual normalized `bubble_boxes` [[x1,y1,x2,y2], ...] (0..1) — keep each speech/SMS bubble as its OWN box, never merge multiple bubbles.\n"
            "3. For each panel in `panel_breakdown`, commit to drawn `visual_subjects`, `subject_gender`, `indoor_or_outdoor`, and `location` BEFORE choosing `actors`.\n"
            "   NEVER bind a female registry character to a panel whose drawn subject is male (and vice versa); use `char_id: null, resolution: 'unknown'` for unnamed figures or off-screen mentions.\n"
            "   Cross-check `visible_text` / `dialogue_read` for explicit setting facts (e.g., an outdoor sport or venue named in dialogue overrides any ambiguous/stale scene label).\n"
            "   Preserve foreground vs background spatial positions (who is standing vs seated) and flag screens/phones faithfully as screens, never physical paper cards.\n"
            "4. Put evidenced color notes in `color_decisions` without changing drawn garment cuts.\n"
            "5. Write a UNIQUE 30-75 word panel-specific `edit_prompt` describing only that crop's visible subjects, gender, age, clothing, pose, setting, props, and lighting; translate manga screentones into clean smooth natural skin and surfaces (never dots/spots/rashes). NEVER copy system boilerplate.\n"
            "6. Write `negative_prompt` without contradicting visible elements.\n\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "page_role": "story",\n'
            '  "classification_dispute": "",\n'
            '  "chapter_id": "",\n'
            '  "scene_id": "",\n'
            '  "dialogue_read": [],\n'
            '  "bubble_boxes": [],\n'
            '  "panel_breakdown": [\n'
            "    {\n"
            '      "panel_index": 1,\n'
            '      "visual_subjects": "",\n'
            '      "subject_gender": "female | male | mixed | none | unknown",\n'
            '      "indoor_or_outdoor": "outdoor | indoor | mixed | unknown",\n'
            '      "location": "",\n'
            '      "ground_material": "",\n'
            '      "lighting": "",\n'
            '      "characters_and_outfits": [],\n'
            '      "action": "",\n'
            '      "actors": [{"char_id": null, "resolution": "unknown"}],\n'
            '      "characters_in_panel": [],\n'
            '      "scene_id": null,\n'
            '      "scene_group": "",\n'
            '      "transition_from_prev": "start | continuous_action | same_scene_angle_cut | time_skip | hard_scene_cut",\n'
            '      "continuity_note": "",\n'
            '      "edit_prompt": ""\n'
            "    }\n"
            "  ],\n"
            '  "color_decisions": {},\n'
            '  "scene_summary": "",\n'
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

        # Isolate context strictly PER PAGE (never merge pages from different chapters into one shared block).
        per_page_ctx_blocks: list[str] = []
        for item in batch_items:
            idx = int(item["page_index"])
            sl: ContextSlice = item["context_slice"]
            ch_label = sl.chapter.chapter_id if sl.chapter else "non_story"
            ctx_body = sl.to_prompt_text(target_language).strip()
            if ctx_body:
                per_page_ctx_blocks.append(
                    f"[Context for page_index={idx} (#{idx + 1}/{total_pages}, role={sl.page_role}, chapter={ch_label})]\n"
                    f"{ctx_body}"
                )
        per_page_ctx = "\n\n".join(per_page_ctx_blocks)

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
            "each edit_prompt must preserve its own <image1> framing and composition."
            if has_style_ref
            else ""
        )
        system_prompt = (
            "Observe each numbered source page and region independently.\n"
            "Use each page's own [Context for page_index=...] block strictly for that page; "
            "never share characters, scenes, or outfits across different chapters.\n"
            "Record only visible subjects, spatial relationships, actions, clothing state, props, "
            "environment, and lighting. Preserve ambiguity ('unknown').\n"
            "Return only supplied region IDs and permitted registry IDs (null for unresolved actors).\n"
            "Apply the requested target style and text policy without altering source-visible facts.\n"
            "Keep each page's edit_prompt concise and faithful to <image1>. "
            "Respond strictly with ONE valid JSON object."
        )

        header = (
            f"Batch of {len(batch_items)} pages (0-based page_index):\n"
            + "\n".join(page_specs)
            + f"\n\nTarget style: {target_style}\n"
            + f"{f'Casting hint: {style.casting_hint}\n' if style.casting_hint else ''}"
            + f"{f'Lighting hint: {style.lighting_hint}\n' if style.lighting_hint else ''}"
            + f"Text / Overlay policy: {text_rule}\n"
            + f"{ref_note}\n"
            + (f"Extra guidance: {extra_guidance.strip()}\n" if extra_guidance.strip() else "")
            + (f"\nPer-Page Isolated Context:\n{per_page_ctx}\n" if per_page_ctx else "")
            + "\nReturn JSON with exact top-level key `pages`:\n"
            "{\n"
            '  "pages": [\n'
            "    {\n"
            '      "page_index": 0,\n'
            '      "page_role": "story",\n'
            '      "classification_dispute": "",\n'
            '      "chapter_id": "",\n'
            '      "scene_id": "",\n'
            '      "dialogue_read": [],\n'
            '      "bubble_boxes": [],\n'
            '      "panel_breakdown": [\n'
            "        {\n"
            '          "panel_index": 1,\n'
            '          "scene_id": null,\n'
            '          "actors": [{"char_id": null, "resolution": "unknown"}],\n'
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
            '          "edit_prompt": ""\n'
            "        }\n"
            "      ],\n"
            '      "color_decisions": {},\n'
            '      "scene_summary": "",\n'
            '      "characters_present": [],\n'
            '      "edit_prompt": "",\n'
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
        style_id: str = "cinematic_live_action",
        style_directive: str = "",
    ) -> PanelAudit:
        """Root-cause visual audit comparing SOURCE vs EXPECTED_PLAN vs RENDERED under the active style."""
        is_full_page = panel_index == 0
        src_uri = encode_bytes_for_vlm(source_crop, max_side=896 if is_full_page else 640, quality=86)
        ren_uri = encode_bytes_for_vlm(rendered_crop, max_side=896 if is_full_page else 640, quality=88)
        scope_desc = "full multi-panel page" if is_full_page else "single panel"
        src_label = "[SOURCE Full Page]" if is_full_page else "[SOURCE Panel Crop]"
        ren_label = "[RENDERED Full Page]" if is_full_page else "[RENDERED Panel Crop]"
        style_note = (
            f"Target medium/style: {style_id}"
            + (f" ({style_directive[:200]})" if style_directive else "")
            + ". Evaluate style adherence ONLY against this requested style — NEVER penalize anime, oil, watercolor, "
            "noir, night scenes, or non-human subjects for not being bright live-action photos."
        )
        system_prompt = (
            f"You are a strict visual QA critic evaluating one {scope_desc}. {style_note}\n"
            "Answer three independent questions before assigning defects:\n"
            "1. source_fact: What is visibly present in [SOURCE]?\n"
            "2. planned_fact: What did expected_facts ask to render?\n"
            "3. rendered_fact: What did [RENDERED] actually produce?\n"
            "SOURCE pixels are ground truth for subject count, framing, pose, setting, props, and clothing state.\n"
            "Assign each defect an explicit `origin`:\n"
            "- 'plan': SOURCE != PLAN and RENDERED matches PLAN (PLAN_HALLUCINATION).\n"
            "- 'render': SOURCE agrees with PLAN, but RENDERED drifted (anatomy/style/exposure/prop/layout).\n"
            "- 'memory': cast identity/profile contradicts SOURCE across panels.\n"
            "- 'composite': individual panels look right but composition lost/corrupted a region.\n"
            "- 'typeset': base art is faithful but dialogue text is missing, clipped, or overflowing.\n"
            "- 'uncertain': insufficient evidence.\n"
            "Valid codes: WRONG_CHARACTER, AGE_STAGE_DRIFT, WRONG_ENVIRONMENT, WARDROBE_DRIFT, POSE_OR_PROP_LOSS, "
            "STYLE_DRIFT_CARTOON, ANATOMY_DEFECT, EXPOSURE_DARK, PLAN_HALLUCINATION, TEXT_OVERFLOW, TEXT_MISSING, "
            "TRANSLATION_ERROR, COMPOSITE_ERROR, LAYOUT_ERROR, UNCERTAIN.\n"
            "If RENDERED matches SOURCE and the requested style with no material defects, return verdict='pass'.\n"
            "Respond strictly with ONE valid JSON object."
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
                    '    {\n'
                    '      "code": "PLAN_HALLUCINATION",\n'
                    '      "origin": "layout | memory | plan | render | composite | typeset | uncertain",\n'
                    '      "severity": "minor | major | critical",\n'
                    '      "observation": "",\n'
                    '      "source_fact": "",\n'
                    '      "planned_fact": "",\n'
                    '      "rendered_fact": "",\n'
                    '      "evidence_ids": []\n'
                    "    }\n"
                    "  ]\n"
                    "}"
                ),
            },
            {"type": "text", "text": src_label},
            {"type": "image_url", "image_url": {"url": src_uri}},
            {"type": "text", "text": ren_label},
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
            origin = str(d.get("origin") or "uncertain").strip().lower()
            if origin not in _VALID_DEFECT_ORIGINS:
                origin = "plan" if code == "PLAN_HALLUCINATION" else "uncertain"
            obs = str(d.get("observation", "")).strip()
            if origin == "uncertain" and obs.upper().startswith("PLAN_HALLUCINATION"):
                origin = "plan"
            sev = str(d.get("severity") or "major").strip().lower()
            if sev not in ("minor", "major", "critical"):
                sev = "major"
            defects.append(
                PanelDefect(
                    code=code,  # type: ignore[arg-type]
                    origin=origin,  # type: ignore[arg-type]
                    severity=sev,  # type: ignore[arg-type]
                    observation=obs,
                    source_fact=str(d.get("source_fact", "")).strip(),
                    planned_fact=str(d.get("planned_fact", "")).strip(),
                    rendered_fact=str(d.get("rendered_fact", "")).strip(),
                    evidence_ids=[str(e).strip() for e in (d.get("evidence_ids") or []) if str(e).strip()],
                )
            )
        return PanelAudit(
            panel_index=panel_index,
            verdict=verdict,  # type: ignore[arg-type]
            defects=defects,
            summary=str(raw.get("summary", "")).strip(),
        )

    async def rank_candidates(
        self,
        source_path: Path,
        candidate_paths: list[Path],
        expected_summary: str,
        style_id: str = "cinematic_live_action",
        style_directive: str = "",
    ) -> dict[str, Any]:
        """Rank up to 4 rendered candidates in a labeled 2x2 grid under the active style preset."""
        from PIL import ImageDraw, ImageFont

        # Preserve exact caller slot indices rather than shifting out missing files silently.
        indexed_valid = [(slot, Path(p)) for slot, p in enumerate(candidate_paths[:4]) if Path(p).exists()]
        if not indexed_valid:
            return {"best_index": 0, "scores": [], "summary": "No readable candidate images."}
        if len(indexed_valid) == 1:
            only_slot = indexed_valid[0][0]
            return {
                "best_index": only_slot,
                "scores": [{"index": only_slot, "total": 100, "note": "Single candidate available."}],
                "summary": "Only one candidate image present.",
            }

        cell_w, cell_h = 512, 512
        cols = 2
        rows = 1 if len(indexed_valid) <= 2 else 2
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.truetype("arial.ttf", 36)
        except Exception:
            font = ImageFont.load_default()

        valid_slots: list[int] = []
        for grid_pos, (orig_slot, cp) in enumerate(indexed_valid):
            valid_slots.append(orig_slot)
            gx = (grid_pos % cols) * cell_w
            gy = (grid_pos // cols) * cell_h
            with Image.open(cp) as cim:
                rgb = cim.convert("RGB")
                rgb.thumbnail((cell_w - 8, cell_h - 8), Image.Resampling.LANCZOS)
                ox = gx + (cell_w - rgb.width) // 2
                oy = gy + (cell_h - rgb.height) // 2
                sheet.paste(rgb, (ox, oy))
            badge_box = (gx + 8, gy + 8, gx + 92, gy + 56)
            draw.rectangle(badge_box, fill=(220, 48, 48))
            draw.text((gx + 22, gy + 12), f"#{orig_slot}", fill=(255, 255, 255), font=font)

        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=88)
        sheet_uri = encode_bytes_for_vlm(buf.getvalue(), max_side=1024, quality=88)
        src_uri = encode_image_for_vlm(Path(source_path), max_side=768, quality=85)

        system_prompt = (
            "You are a visual QA judge ranking labeled candidate renders against the SOURCE page. "
            "Score each candidate 0-25 on 4 style-aware criteria (total 0-100): "
            "(1) style_adherence (faithful to the requested target style/medium — NOT forced photorealism if style is anime/oil/watercolor/etc.), "
            "(2) integrity (intact anatomy, geometry, and composition with no severe artifacts), "
            "(3) lighting (matches the source scene's intended lighting mood and readable exposure), "
            "(4) fidelity (accurate subject count, identity, clothing state, props, and layout matching SOURCE). "
            "Pick the highest-scoring label ID as `best_index`. Respond strictly with one JSON object."
        )
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Target style: {style_id}"
                    + (f" — {style_directive[:200]}" if style_directive else "")
                    + f"\nExpected scene summary: {expected_summary}\n"
                    f"Candidate labels shown in grid: {valid_slots}\n\n"
                    "Return JSON with exact keys:\n"
                    "{\n"
                    f'  "best_index": {valid_slots[0]},\n'
                    '  "scores": [\n'
                    f'    {{"index": {valid_slots[0]}, "style_adherence": 22, "integrity": 20, "lighting": 21, "fidelity": 22, "total": 85, "note": ""}}\n'
                    "  ],\n"
                    '  "summary": "1 concise sentence explaining why best_index won"\n'
                    "}"
                ),
            },
            {"type": "text", "text": "[SOURCE Page]"},
            {"type": "image_url", "image_url": {"url": src_uri}},
            {"type": "text", "text": "[LABELED CANDIDATES GRID]"},
            {"type": "image_url", "image_url": {"url": sheet_uri}},
        ]
        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=1800,
            temperature=0.1,
        )
        best_idx = _coerce_int(raw.get("best_index"), valid_slots[0])
        if best_idx not in valid_slots:
            best_idx = valid_slots[0]
        scores = [s for s in (raw.get("scores") or []) if isinstance(s, dict)]
        return {
            "best_index": best_idx,
            "scores": scores,
            "summary": str(raw.get("summary", "")).strip(),
        }

    async def resolve_character_conflict(
        self,
        character: CharacterProfile,
        sample_crops: list[tuple[str, bytes]],
        chapter_title: str = "",
    ) -> dict[str, Any]:
        """Resolve a conflicting character profile using source crops & evidence, allowing insufficient_evidence."""
        system_prompt = (
            "You are a continuity editor resolving a conflicting character profile using attached crops and dialogue quotes. "
            "Determine gender/presentation, life stage, and intrinsic physical traits only (never page-specific outfits or backgrounds). "
            "If the provided evidence is genuinely insufficient or contradictory, return gender_status='insufficient_evidence' "
            "instead of guessing. Respond strictly with ONE valid JSON object."
        )
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Chapter: {chapter_title or 'unspecified'}\n"
                    f"char_id: {character.char_id}\n"
                    f"canonical_name: {character.canonical_name}\n"
                    f"aliases: {character.aliases}\n"
                    f"current_gender: {character.gender_and_pronouns}\n"
                    f"current_life_stage: {character.life_stage}\n"
                    f"current_appearance: {character.appearance}\n"
                    f"evidence_quotes: {character.evidence_quotes[:8]}\n\n"
                    "Return JSON with exact keys:\n"
                    "{\n"
                    '  "gender_and_pronouns": "",\n'
                    '  "gender_status": "confirmed | conflict | insufficient_evidence",\n'
                    '  "life_stage": "child | high_school_student | young_adult | adult | middle_aged | elderly | unknown",\n'
                    '  "appearance": "concise intrinsic traits only (no outfits or scenes)",\n'
                    '  "reasoning": "1 concise sentence explaining the evidence"\n'
                    "}"
                ),
            }
        ]
        for label, img_bytes in sample_crops[:3]:
            uri = encode_bytes_for_vlm(img_bytes, max_side=768, quality=86)
            user_content.append({"type": "text", "text": f"[{label}]"})
            user_content.append({"type": "image_url", "image_url": {"url": uri}})

        raw = await self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=1400,
            temperature=0.1,
        )
        raw_status = str(raw.get("gender_status") or "conflict").strip().lower()
        if raw_status == "insufficient_evidence":
            g_status = "unknown"
        elif raw_status in ("confirmed", "conflict"):
            g_status = raw_status
        else:
            g_status = "conflict"
        stage = str(raw.get("life_stage") or character.life_stage or "unknown").strip().lower()
        if stage not in _VALID_LIFE_STAGES:
            stage = character.life_stage or "unknown"
        return {
            "gender_and_pronouns": str(raw.get("gender_and_pronouns") or character.gender_and_pronouns).strip(),
            "gender_status": g_status,
            "life_stage": stage,
            "appearance": str(raw.get("appearance") or character.appearance).strip(),
            "reasoning": str(raw.get("reasoning") or "").strip(),
        }
