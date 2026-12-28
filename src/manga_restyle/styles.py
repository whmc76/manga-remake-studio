"""Style presets and speech-bubble handling policies."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from .config import CONFIG_DIR

USER_STYLES_FILE = CONFIG_DIR / "styles.json"


class BubblePolicy(str, Enum):
    PRESERVE_BUBBLES = "preserve_bubbles"
    REMOVE_BUBBLES = "remove_bubbles"


class StylePreset(BaseModel):
    id: str
    name_zh: str
    name_en: str
    description: str
    style_directive: str
    negative_prompt: str
    casting_hint: str = ""
    lighting_hint: str = ""


BUILTIN_STYLES: list[StylePreset] = [
    StylePreset(
        id="cinematic_live_action",
        name_zh="电影级真人写实",
        name_en="Cinematic Live-Action",
        description="35mm 电影摄影质感，真实皮肤毛孔、发丝、布料纹理与物理光影。",
        style_directive=(
            "Convert this manga page into authentic cinematic live-action 35mm movie stills. "
            "Replace all drawn lines, screentones, and ink hatching with real human actors, "
            "realistic skin pores, natural eyes and hair strands, physically accurate fabric weaves, "
            "and real-world architectural environments shot on anamorphic cinema lenses with natural shallow depth of field."
        ),
        negative_prompt=(
            "anime, manga, cartoon, 2D illustration, cel shading, ink outlines, screentone, "
            "comic hatching, plastic skin, doll face, 3D CGI render, deformed anatomy, blurry"
        ),
        casting_hint=(
            "Natural East Asian live-action actors matching each character's age, build, hair, "
            "and facial proportions unless the artwork explicitly depicts a different ethnicity."
        ),
        lighting_hint="Natural cinematic lighting, subtle film grain, balanced contrast, realistic shadows.",
    ),
    StylePreset(
        id="japanese_film_drama",
        name_zh="日系胶片写真 / 日剧质感",
        name_en="Japanese Film Drama",
        description="富士胶片色调，柔和自然日光与生活化日剧氛围。",
        style_directive=(
            "Transform this manga page into candid Japanese live-action film photography shot on "
            "Fujifilm Pro 400H 35mm film. Realistic Japanese actors, everyday natural expressions, "
            "authentic interior and street textures, soft daylight, gentle halation, and fine organic film grain."
        ),
        negative_prompt=(
            "manga drawing, anime, heavy ink lines, screentone, oversaturated HDR, neon glow, "
            "plastic skin, 3D render, westernized cosplay look, blurry"
        ),
        casting_hint="Naturalistic Japanese drama cast with subtle, unpolished everyday styling.",
        lighting_hint="Soft diffused daylight, muted pastel highlights, gentle warm-green film shadows.",
    ),
    StylePreset(
        id="full_color_anime",
        name_zh="高清全彩日漫",
        name_en="Full-Color Theatrical Anime",
        description="现代剧场版动画质感，通透赛璐珞上色、细腻光影与锐利线稿。",
        style_directive=(
            "Colorize and elevate this manga page into modern theatrical-quality full-color Japanese anime "
            "key visuals. Clean refined ink linework, crisp cel shading with soft atmospheric gradients, "
            "vivid expressive eyes, detailed painted backgrounds, and rich cinematic rim lighting."
        ),
        negative_prompt=(
            "monochrome, grayscale, uncolored screentone, muddy colors, sloppy sketch lines, "
            "live-action photo, distorted anatomy, low resolution"
        ),
        casting_hint="Stay faithful to the original manga character designs with clean cohesive anime palettes.",
        lighting_hint="Rich volumetric sunlight, crisp bounce light, atmospheric depth.",
    ),
    StylePreset(
        id="painterly_oil",
        name_zh="厚涂油画 / 概念艺术",
        name_en="Painterly Oil Concept Art",
        description="可见油画笔触与强烈明暗对比，复古插画与概念原画质感。",
        style_directive=(
            "Repaint this manga page as rich painterly oil illustration and fine-art concept painting. "
            "Visible expressive brushwork, subtle canvas impasto texture, dramatic chiaroscuro lighting, "
            "harmonious glazed color palettes, and sculptural form rendering replacing monochrome hatching."
        ),
        negative_prompt=(
            "flat cel shading, black and white screentone, crisp vector lineart, photograph, "
            "plastic 3D render, muddy gray tones, messy artifacts"
        ),
        casting_hint="Expressive painterly portraits preserving each character's silhouette and emotion.",
        lighting_hint="Dramatic directional chiaroscuro with warm key light and deep cool shadows.",
    ),
    StylePreset(
        id="cyberpunk_noir",
        name_zh="赛博朋克霓虹",
        name_en="Cyberpunk Neon Noir",
        description="潮湿雨夜反射、青蓝与洋红实景边缘光、浓郁电影雾气。",
        style_directive=(
            "Reimagine this manga page in cinematic live-action cyberpunk noir photography. "
            "Realistic human actors, rain-slicked surfaces, reflective neon signage, atmospheric haze, "
            "high-contrast cyan and magenta practical rim lighting, damp urban fabrics, and 35mm night film grain."
        ),
        negative_prompt=(
            "black and white manga, cartoon, flat daylight, screentone, ink hatching, "
            "plastic toy look, washed out colors, blurry"
        ),
        casting_hint="Grounded live-action cast with moody night-scene makeup and realistic wet hair.",
        lighting_hint="Practical neon cyan, amber, and magenta rim lights cutting through dark blue shadows.",
    ),
    StylePreset(
        id="watercolor_ink",
        name_zh="水彩手绘插画",
        name_en="Watercolor Illustration",
        description="冷压水彩纸肌理、通透颜料晕染与柔和手绘线条。",
        style_directive=(
            "Transform this manga page into delicate hand-painted watercolor illustration on cold-press "
            "textured cotton paper. Luminous translucent pigment washes, soft wet-on-wet color bleeds, "
            "subtle brown-sepia ink contours, and airy sunlit negative space."
        ),
        negative_prompt=(
            "digital airbrush gloss, photorealistic skin, harsh black screentone, thick comic ink, "
            "3D CGI, neon glow, muddy opaque paint"
        ),
        casting_hint="Graceful illustrated figures keeping exact poses and gentle expressive features.",
        lighting_hint="Soft airy natural light with warm paper highlights and cool translucent shadows.",
    ),
    StylePreset(
        id="unreal_3d_cg",
        name_zh="3D 写实 CG 渲染",
        name_en="Realistic 3D CG Render",
        description="物理渲染、次表面散射皮肤、真实毛发与高精度布料材质。",
        style_directive=(
            "Convert this manga page into high-end photorealistic 3D CG film frames rendered in a "
            "modern path-traced engine. Physically based materials, subsurface scattering on skin, "
            "detailed groomed hair strands, realistic cloth micro-textures, and cinematic depth of field."
        ),
        negative_prompt=(
            "2D manga, black and white screentone, ink outlines, flat cel shading, low-poly mesh, "
            "glossy plastic mannequin, blurry artifacts"
        ),
        casting_hint="Stylized-realistic CG characters faithfully reflecting the manga's proportions and expressions.",
        lighting_hint="Path-traced global illumination with crisp specular highlights and soft bounce fill.",
    ),
    StylePreset(
        id="custom",
        name_zh="自定义风格",
        name_en="Custom Style",
        description="完全使用你输入的自定义风格提示词进行重绘。",
        style_directive="",
        negative_prompt="low quality, blurry, deformed anatomy, artifacts",
        casting_hint="",
        lighting_hint="",
    ),
]


def load_styles(extra_path: Path | None = None) -> list[StylePreset]:
    """Return built-in presets merged with optional user custom presets."""
    by_id: dict[str, StylePreset] = {s.id: s for s in BUILTIN_STYLES}
    path = extra_path or USER_STYLES_FILE
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for item in raw:
                preset = StylePreset.model_validate(item)
                by_id[preset.id] = preset
    return list(by_id.values())


def get_style(style_id: str, extra_path: Path | None = None) -> StylePreset:
    for preset in load_styles(extra_path):
        if preset.id == style_id:
            return preset
    raise KeyError(f"Unknown style preset: {style_id}")


def bubble_policy_instruction(policy: BubblePolicy) -> str:
    if policy == BubblePolicy.REMOVE_BUBBLES:
        return (
            "Remove ALL speech bubbles, narration boxes, captions, and floating sound-effect text, "
            "seamlessly reconstructing the background, hair, clothing, and scenery behind them as clean "
            "textless imagery while keeping the panel layout and character composition intact."
        )
    return (
        "Preserve all manga panel borders, gutters, speech bubbles, narration boxes, and dialogue text "
        "in their exact original positions with crisp, legible lettering matching the original page, "
        "while fully restyling all artwork inside the panels."
    )
