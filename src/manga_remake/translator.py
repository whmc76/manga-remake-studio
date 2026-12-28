"""Structured speech-bubble detection and glossary-consistent multilingual translation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .llm_client import LocalVLMClient, encode_image_for_vlm
from .memory import ContextSlice
from .styles import LANGUAGE_NAMES

BubbleType = Literal["speech", "thought", "narration", "sfx"]
TextOrientation = Literal["vertical", "horizontal"]

_TRAD_CHARS = set("這為說沒灘澤瀨練學賽個們會來時還過後關裡點廣機體變對與從經無發應動開頭問實長門業進聲")
_SIMP_CHARS = set("这为说没滩泽濑练学赛个们会来时还过后关里点广机体变对与从经无发应动开头问实长门业进声")


def _normalize_lang_code(code: str) -> str:
    c = str(code or "").strip().replace("_", "-").lower()
    if not c:
        return ""
    if c in ("zh-tw", "zh-hk", "zh-hant", "tc", "traditional"):
        return "zh-TW"
    if c in ("zh-cn", "zh-sg", "zh-hans", "zh", "sc", "simplified"):
        return "zh-CN"
    if c.startswith("ja") or c == "jp":
        return "ja"
    if c.startswith("ko") or c == "kr":
        return "ko"
    if c.startswith("en"):
        return "en"
    return code.strip()


def detect_language_from_texts(texts: list[str], fallback: str = "") -> str:
    """Deterministically detect source language from dialogue strings (zero LLM calls)."""
    joined = " ".join(str(t or "") for t in texts).strip()
    if not joined:
        return _normalize_lang_code(fallback)

    kana = sum(1 for ch in joined if ("\u3040" <= ch <= "\u30ff") or ("\u31f0" <= ch <= "\u31ff"))
    hangul = sum(1 for ch in joined if "\uac00" <= ch <= "\ud7af")
    han = sum(1 for ch in joined if "\u4e00" <= ch <= "\u9fff")
    latin = sum(1 for ch in joined if ("a" <= ch.lower() <= "z"))

    if hangul >= 2 and hangul >= kana:
        return "ko"
    if kana >= 2 and (han == 0 or kana >= han * 0.25):
        return "ja"
    if han >= 2:
        trad_hits = sum(1 for ch in joined if ch in _TRAD_CHARS)
        simp_hits = sum(1 for ch in joined if ch in _SIMP_CHARS)
        if trad_hits > simp_hits:
            return "zh-TW"
        if simp_hits > trad_hits:
            return "zh-CN"
        fb = _normalize_lang_code(fallback)
        return fb if fb in ("zh-TW", "zh-CN", "ja") else "zh-CN"
    if latin >= 4:
        return "en"
    return _normalize_lang_code(fallback)


def languages_match(source_lang: str, target_lang: str) -> bool:
    """Return True when no translation is needed (keep_original or same normalized language)."""
    tgt = _normalize_lang_code(target_lang)
    if not tgt or tgt.lower() == "keep_original":
        return True
    src = _normalize_lang_code(source_lang)
    if not src:
        return False
    return src == tgt


def is_zh_variant_pair(source_lang: str, target_lang: str) -> bool:
    """Return True when source and target are Simplified/Traditional Chinese variants."""
    src = _normalize_lang_code(source_lang)
    tgt = _normalize_lang_code(target_lang)
    return {src, tgt} == {"zh-CN", "zh-TW"}


def detect_language_hint_from_name(name: str) -> str:
    """Infer coarse source language from common manga release tags when dialogue isn't scanned yet."""
    low = str(name or "").lower()
    if any(tok in low for tok in ("繁體", "繁体", "chinese trad", "zh-tw", "big5")):
        return "zh-TW"
    if any(tok in low for tok in ("中国翻訳", "中国翻译", "漢化", "汉化", "中文", "简体", "簡體", "zh-cn")):
        return "zh-CN"
    if any(tok in low for tok in ("english", "[eng]")):
        return "en"
    if any(tok in low for tok in ("korean", "[kr]", "한국어")):
        return "ko"
    return ""


class BubbleItem(BaseModel):
    """Normalized dialogue bubble with multilingual cached translations."""

    id: str
    bbox: list[float]  # Normalized [x1, y1, x2, y2] in [0.0, 1.0]
    bubble_type: BubbleType = "speech"
    orientation: TextOrientation = "vertical"
    speaker: str = ""
    source_text: str = ""
    translations: dict[str, str] = Field(default_factory=dict)
    render: bool = True

    def text_for_language(self, lang: str) -> str:
        if not lang or lang == "keep_original":
            return self.source_text.strip()
        return (self.translations.get(lang) or self.source_text).strip()


def normalize_bbox(raw_bbox: Any) -> list[float] | None:
    """Normalize [x1, y1, x2, y2] from either 0..1000 or 0..1 coordinates into clamped [0..1]."""
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    try:
        vals = [float(v) for v in raw_bbox]
    except (TypeError, ValueError):
        return None

    scale = 1000.0 if max(abs(v) for v in vals) > 1.5 else 1.0
    x1, y1, x2, y2 = (max(0.0, min(1.0, v / scale)) for v in vals)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    w = x2 - x1
    h = y2 - y1
    area = w * h
    if w < 0.015 or h < 0.015 or area > 0.28:
        return None
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def clean_bubbles(raw_items: list[dict[str, Any]], target_language: str) -> list[BubbleItem]:
    """Validate, normalize coordinates, deduplicate overlaps, and assign clean IDs."""
    cleaned: list[BubbleItem] = []
    for idx, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            continue
        bbox = normalize_bbox(raw.get("bbox_1000") or raw.get("bbox"))
        if bbox is None:
            continue
        source_text = str(raw.get("source_text", "")).strip()
        if not source_text:
            continue

        btype_raw = str(raw.get("bubble_type", "speech")).strip().lower()
        btype: BubbleType = (
            btype_raw if btype_raw in ("speech", "thought", "narration", "sfx") else "speech"  # type: ignore[assignment]
        )
        ori_raw = str(raw.get("orientation", "")).strip().lower()
        if ori_raw in ("vertical", "horizontal"):
            ori: TextOrientation = ori_raw  # type: ignore[assignment]
        else:
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            ori = "vertical" if h > w * 1.1 else "horizontal"

        if any(_bbox_iou(bbox, prev.bbox) > 0.72 for prev in cleaned):
            continue

        translations: dict[str, str] = {}
        raw_trans = raw.get("translations")
        if isinstance(raw_trans, dict):
            for k, v in raw_trans.items():
                if str(k).strip() and str(v).strip():
                    translations[str(k).strip()] = str(v).strip()

        single_tr = str(raw.get("translated_text", "")).strip()
        if target_language and target_language != "keep_original" and single_tr:
            translations[target_language] = single_tr

        render_flag = raw.get("render")
        if isinstance(render_flag, bool):
            should_render = render_flag
        else:
            should_render = btype != "sfx"

        bid = str(raw.get("id") or f"b{idx + 1}").strip()
        if any(prev.id == bid for prev in cleaned):
            bid = f"b{len(cleaned) + 1}"

        cleaned.append(
            BubbleItem(
                id=bid,
                bbox=bbox,
                bubble_type=btype,
                orientation=ori,
                speaker=str(raw.get("speaker", "")).strip(),
                source_text=source_text,
                translations=translations,
                render=should_render,
            )
        )
    return cleaned


async def extract_and_translate_bubbles(
    vlm: LocalVLMClient,
    page_path: Path,
    context_slice: ContextSlice,
    target_language: str = "zh-CN",
    detected_source_language: str = "",
) -> list[BubbleItem]:
    """Detect speech/thought/narration bubbles with bbox_1000 and translate in one VLM pass.

    When ``detected_source_language`` matches ``target_language``, skips translation
    and runs OCR + bounding-box detection only so original wording is preserved.
    """
    lang_label = LANGUAGE_NAMES.get(target_language, target_language)
    context_text = context_slice.to_prompt_text(target_language)
    same_lang = languages_match(detected_source_language, target_language)
    skip_translation = same_lang or is_zh_variant_pair(detected_source_language, target_language)
    need_translation = bool(target_language and target_language != "keep_original" and not skip_translation)

    system_prompt = (
        "You are a precision manga letterer, OCR specialist, and literary translator. "
        "Detect EVERY dialogue speech bubble, thought bubble, and narration box on this manga page "
        "in standard Japanese manga reading order (top-to-bottom, right-to-left). "
        "CRITICAL COORDINATE FORMAT: Output `bbox_1000: [x1, y1, x2, y2]` on a 0..1000 integer scale "
        "matching the outer boundary of each speech bubble/narration box (NOT just a single line of text!). "
        "Exclude pure decorative background art, logos, and floating hand-drawn SFX onomatopoeia (do NOT emit SFX bubbles). "
        "Respond strictly with a single valid JSON object."
    )

    translate_clause = (
        f"Translate each bubble naturally into {lang_label}, strictly respecting the glossary terms, "
        f"character gender/pronouns, and speech style from the context slice below. "
        f"Store the result in `translations.{target_language}`."
        if need_translation
        else (
            "STRICT VERBATIM OCR ONLY (NO TRANSLATION): Transcribe every Chinese/source speech bubble "
            "character-for-character EXACTLY as printed on the page. Do NOT paraphrase, rewrite, or invent "
            "dialogue! Copy `source_text` verbatim without adding `translated_text`."
        )
    )

    user_prompt = (
        f"{translate_clause}\n"
        f"{f'\nBookMemory & Context Slice:\n{context_text}\n' if context_text else ''}\n"
        "Return JSON with exact schema:\n"
        "{\n"
        '  "bubbles": [\n'
        "    {\n"
        '      "id": "b1",\n'
        '      "bbox_1000": [780, 560, 880, 740],\n'
        '      "bubble_type": "speech | thought | narration",\n'
        '      "orientation": "vertical | horizontal",\n'
        '      "speaker": "character name or narrator",\n'
        '      "source_text": "exact transcribed text from this bubble (single clean string, no artificial linebreaks)"'
        + (f',\n      "translated_text": "natural translation in {lang_label}"\n' if need_translation else "\n")
        + "    }\n"
        "  ]\n"
        "}"
    )

    high_res_side = min(max(vlm.max_image_side, 1280), 1536)
    uri = encode_image_for_vlm(page_path, max_side=high_res_side, quality=92)
    raw = await vlm.chat_json(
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
        max_tokens=4096,
        temperature=0.2,
    )
    items = raw.get("bubbles") or []
    bubbles = clean_bubbles(items, target_language=target_language)
    if skip_translation and target_language and target_language != "keep_original":
        for b in bubbles:
            if b.source_text.strip() and not b.translations.get(target_language):
                b.translations[target_language] = b.source_text.strip()
    return bubbles


async def translate_existing_bubbles(
    vlm: LocalVLMClient,
    bubbles: list[BubbleItem],
    context_slice: ContextSlice,
    target_language: str,
    detected_source_language: str = "",
) -> list[BubbleItem]:
    """Fast text-only contextual translation for already-detected bubbles (no image re-upload).

    Performs ZERO LLM calls when ``detected_source_language`` already matches ``target_language``.
    """
    if not bubbles:
        return []
    if not target_language or target_language == "keep_original":
        return [b.model_copy(deep=True) for b in bubbles]
    if languages_match(detected_source_language, target_language) or is_zh_variant_pair(
        detected_source_language, target_language
    ):
        copied: list[BubbleItem] = []
        for b in bubbles:
            cb = b.model_copy(deep=True)
            if cb.source_text.strip():
                cb.translations[target_language] = cb.source_text.strip()
            copied.append(cb)
        return copied

    lang_label = LANGUAGE_NAMES.get(target_language, target_language)
    context_text = context_slice.to_prompt_text(target_language)
    lines_payload = [
        {
            "id": b.id,
            "bubble_type": b.bubble_type,
            "speaker": b.speaker,
            "source_text": b.source_text,
            "existing_zh": b.translations.get("zh-CN", ""),
        }
        for b in bubbles
        if b.source_text.strip()
    ]

    system_prompt = (
        f"You are a professional manga translator translating dialogue into {lang_label}. "
        "Keep every line concise, natural, idiomatic, and suitable to fit inside a manga speech bubble. "
        "STRICTLY obey the terminology glossary, character pronouns, and speech styles provided. "
        "Respond strictly with a single valid JSON object."
    )
    user_prompt = (
        f"{f'Context & Glossary:\n{context_text}\n\n' if context_text else ''}"
        f"Translate these bubbles into {lang_label}:\n"
        f"{json.dumps(lines_payload, ensure_ascii=False, indent=2)}\n\n"
        "Return JSON with exact schema:\n"
        "{\n"
        '  "translations": {\n'
        '    "b1": "translated line..."\n'
        "  }\n"
        "}"
    )

    raw = await vlm.chat_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=3072,
        temperature=0.25,
    )
    tr_map = raw.get("translations") or {}
    updated: list[BubbleItem] = []
    for b in bubbles:
        copy_b = b.model_copy(deep=True)
        new_text = str(tr_map.get(b.id, "")).strip() if isinstance(tr_map, dict) else ""
        if new_text:
            copy_b.translations[target_language] = new_text
        updated.append(copy_b)
    return updated
