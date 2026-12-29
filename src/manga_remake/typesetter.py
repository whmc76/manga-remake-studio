"""Deterministic supersampled Pillow typesetting engine for crisp multilingual manga lettering."""

from __future__ import annotations

from collections import deque
import os
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .translator import BubbleItem

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_VERTICAL_PUNCT_MAP = str.maketrans(
    {
        "（": "︵",
        "）": "︶",
        "(": "︵",
        ")": "︶",
        "「": "﹁",
        "」": "﹂",
        "『": "﹃",
        "』": "﹄",
        "【": "︻",
        "】": "︼",
        "《": "︽",
        "》": "︾",
        "〈": "︿",
        "〉": "﹀",
        "—": "丨",
        "ー": "丨",
        "－": "丨",
        "-": "丨",
        "~": "︴",
        "〜": "︴",
        "～": "︴",
        "…": "︙",
    }
)
_NO_START_CHARS = set("，。、！？：；,.!?:;」』】）》〉︶﹂﹄︼︾﹀…")


def _candidate_cjk_fonts() -> list[Path]:
    home = Path.home()
    candidates: list[Path] = [
        home / ".manga-remake" / "fonts" / "NotoSansCJKsc-Bold.otf",
        home / ".manga-remake" / "fonts" / "NotoSansCJKsc-Regular.otf",
        home / ".manga-localizer-studio" / "fonts" / "NotoSansCJKsc-Bold.otf",
    ]
    for font_dir in (
        home / ".manga-remake" / "fonts",
        home / ".manga-localizer-studio" / "fonts",
        home / ".local" / "share" / "fonts",
    ):
        if font_dir.exists():
            candidates.extend(sorted(font_dir.glob("*CJK*.*")))
            candidates.extend(sorted(font_dir.glob("NotoSans*.*")))

    win_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates.extend(
        [
            win_dir / "msyhbd.ttc",
            win_dir / "simhei.ttf",
            win_dir / "msyh.ttc",
            win_dir / "YuGothB.ttc",
            win_dir / "meiryob.ttc",
            win_dir / "malgunbd.ttf",
        ]
    )
    candidates.extend(
        [
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
            Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"),
            Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        ]
    )
    return candidates


def _candidate_latin_fonts() -> list[Path]:
    win_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    return [
        win_dir / "segoeuib.ttf",
        win_dir / "arialbd.ttf",
        win_dir / "comicbd.ttf",
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]


def discover_fonts(custom_font_path: str = "") -> tuple[Path | None, Path | None]:
    """Return (cjk_font_path, latin_font_path) discovered cross-platform."""
    explicit = custom_font_path.strip() or os.environ.get("MANGA_REMAKE_FONT", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.exists() and p.is_file():
            return p, p

    cjk_font: Path | None = None
    for cand in _candidate_cjk_fonts():
        if cand.exists() and cand.is_file():
            cjk_font = cand
            break

    latin_font: Path | None = None
    for cand in _candidate_latin_fonts():
        if cand.exists() and cand.is_file():
            latin_font = cand
            break

    if latin_font is None:
        latin_font = cjk_font
    if cjk_font is None:
        cjk_font = latin_font
    return cjk_font, latin_font


def probe_fonts(custom_font_path: str = "") -> dict[str, str]:
    cjk, latin = discover_fonts(custom_font_path)
    return {
        "cjk_font": str(cjk) if cjk else "",
        "latin_font": str(latin) if latin else "",
        "ok": "true" if (cjk or latin) else "false",
    }


def _load_font(font_path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path is not None:
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _is_cjk_text(text: str) -> bool:
    if not text:
        return False
    cjk_chars = len(_CJK_RE.findall(text))
    return cjk_chars >= max(1, len(text.replace(" ", "")) * 0.25)


def _should_render_vertical(bubble: BubbleItem, text: str, lang: str, w: float, h: float) -> bool:
    if lang in ("en", "ko"):
        return False
    if lang in ("zh-CN", "zh-TW", "ja"):
        is_cjk_lang = True
    else:
        is_cjk_lang = _is_cjk_text(text)
    if not is_cjk_lang:
        return False
    return bubble.orientation == "vertical" and h >= w * 0.9


from .text_regions import (
    box_iou as _box_iou,
    composite_verified_source_regions,
    detect_enclosed_bubble_candidates,
    extract_bubble_mask_roi,
)


def _detect_white_bubble_candidates(
    source_path: Path,
    work_width: int = 560,
) -> list[dict[str, Any]]:
    """Delegate enclosed bubble candidate detection to unified text_regions module."""
    return detect_enclosed_bubble_candidates(source_path, work_width=work_width)


def detect_white_bubbles(source_path: Path, work_width: int = 560) -> list[list[float]]:
    """Return normalized [x1, y1, x2, y2] bboxes of white speech bubbles in the source page."""
    return [c["bbox"] for c in detect_enclosed_bubble_candidates(source_path, work_width=work_width)]


def _match_candidate_box(
    box: list[float],
    candidates: list[list[float]],
    used: set[int],
    max_center_dist: float = 0.12,
) -> int | None:
    bcx = (box[0] + box[2]) * 0.5
    bcy = (box[1] + box[3]) * 0.5
    best_idx: int | None = None
    best_score: tuple[float, float] = (-1.0, -999.0)
    for c_idx, cand in enumerate(candidates):
        if c_idx in used:
            continue
        ccx = (cand[0] + cand[2]) * 0.5
        ccy = (cand[1] + cand[3]) * 0.5
        dist = ((bcx - ccx) ** 2 + (bcy - ccy) ** 2) ** 0.5
        inside = cand[0] <= bcx <= cand[2] and cand[1] <= bcy <= cand[3]
        if dist >= max_center_dist and not inside:
            continue
        iou = _box_iou(box, cand)
        score = (iou + (0.25 if inside else 0.0), -dist)
        if score > best_score:
            best_score = score
            best_idx = c_idx
    return best_idx


def snap_bubbles_to_source(
    source_path: Path,
    bubbles: list[BubbleItem],
) -> list[BubbleItem]:
    """Snap non-SFX bubble bboxes to real white speech bubbles detected in the source page."""
    if not bubbles or not source_path.exists():
        return list(bubbles)
    candidates = detect_white_bubbles(source_path)
    if not candidates:
        return list(bubbles)
    used: set[int] = set()
    snapped: list[BubbleItem] = []
    for b in bubbles:
        if b.bubble_type == "sfx" or not b.render:
            snapped.append(b)
            continue
        idx = _match_candidate_box(list(b.bbox), candidates, used)
        if idx is not None:
            used.add(idx)
            snapped.append(b.model_copy(update={"bbox": list(candidates[idx])}))
        else:
            snapped.append(b)
    return snapped


def _extract_bubble_mask_roi(gray_roi: Image.Image) -> Image.Image | None:
    """Delegate ROI bubble mask extraction to unified text_regions module."""
    return extract_bubble_mask_roi(gray_roi, require_glyphs=True)


def composite_original_bubbles_from_source(
    source_path: Path,
    base_image_path: Path,
    output_path: Path,
    seed_boxes: list[list[float]] | None = None,
) -> tuple[Path, int]:
    """Composite verified original speech/SMS/open/borderless text regions onto a clean base render."""
    res = composite_verified_source_regions(
        source_path=source_path,
        base_image_path=base_image_path,
        output_path=output_path,
        seed_boxes=seed_boxes,
    )
    return Path(res.output_path), len(res.preserved_ids)


def _resolve_panel_rect(
    cx: float,
    cy: float,
    panel_bboxes: list[list[int]] | None,
    page_rect: list[float],
) -> list[float]:
    if not panel_bboxes:
        return page_rect
    for pb in panel_bboxes:
        if len(pb) == 4 and pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[3]:
            return [
                max(page_rect[0], float(pb[0])),
                max(page_rect[1], float(pb[1])),
                min(page_rect[2], float(pb[2])),
                min(page_rect[3], float(pb[3])),
            ]
    return page_rect


def _prepare_bubble_rects(
    bubbles: list[BubbleItem],
    target_language: str,
    img_w: int,
    img_h: int,
    panel_bboxes: list[list[int]] | None = None,
) -> list[dict[str, Any]]:
    """Resolve pixel boxes, rebalance narrow vertical boxes for horizontal text, and reduce overlaps safely."""
    margin = max(6.0, img_w * 0.012)
    page_rect = [margin, margin, float(img_w) - margin, float(img_h) - margin]
    items: list[dict[str, Any]] = []

    for b in bubbles:
        if not b.render:
            continue
        text = b.text_for_language(target_language)
        if not text:
            continue
        x1 = b.bbox[0] * img_w
        y1 = b.bbox[1] * img_h
        x2 = b.bbox[2] * img_w
        y2 = b.bbox[3] * img_h
        bw = max(24.0, x2 - x1)
        bh = max(24.0, y2 - y1)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        p_rect = _resolve_panel_rect(cx, cy, panel_bboxes, page_rect)

        vertical = _should_render_vertical(b, text, target_language, bw, bh)
        rebalanced = False
        if not vertical and b.bubble_type != "sfx" and (bw / bh) < 0.78:
            # Tall-to-Horizontal rebalancing so English sentences sit cleanly inside balanced boxes.
            target_w = min(max(bw * 1.95, bh * 0.85, img_w * 0.145), img_w * 0.34)
            target_h = max(bh * 0.62, min(bh, img_h * 0.24), target_w * 0.56)
            bw = target_w
            bh = target_h
            x1 = cx - bw * 0.5
            x2 = cx + bw * 0.5
            y1 = cy - bh * 0.5
            y2 = cy + bh * 0.5
            rebalanced = True

        # Clamp inside owning panel (or canvas margins)
        if x1 < p_rect[0]:
            x2 += p_rect[0] - x1
            x1 = p_rect[0]
        if x2 > p_rect[2]:
            x1 -= x2 - p_rect[2]
            x2 = p_rect[2]
        if y1 < p_rect[1]:
            y2 += p_rect[1] - y1
            y1 = p_rect[1]
        if y2 > p_rect[3]:
            y1 -= y2 - p_rect[3]
            y2 = p_rect[3]
        x1 = max(p_rect[0], x1)
        y1 = max(p_rect[1], y1)
        x2 = min(p_rect[2], max(x1 + 24.0, x2))
        y2 = min(p_rect[3], max(y1 + 24.0, y2))

        items.append(
            {
                "bubble": b,
                "text": text,
                "vertical": vertical,
                "rebalanced": rebalanced,
                "panel_rect": p_rect,
                "rect": [x1, y1, x2, y2],
            }
        )

    # Lightweight pairwise overlap nudge pass ONLY when at least one bubble was rebalanced
    # (never shove untouched vertical CJK speech bubbles onto character faces).
    pad = max(4.0, img_w * 0.004)
    for _ in range(6):
        moved = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if not (items[i]["rebalanced"] or items[j]["rebalanced"]):
                    continue
                a = items[i]["rect"]
                b = items[j]["rect"]
                ox = min(a[2], b[2]) - max(a[0], b[0]) + pad
                oy = min(a[3], b[3]) - max(a[1], b[1]) + pad
                if ox > 0 and oy > 0:
                    moved = True
                    if ox < oy:
                        shift = ox * 0.5
                        if (a[0] + a[2]) <= (b[0] + b[2]):
                            a[0] -= shift
                            a[2] -= shift
                            b[0] += shift
                            b[2] += shift
                        else:
                            a[0] += shift
                            a[2] += shift
                            b[0] -= shift
                            b[2] -= shift
                    else:
                        shift = oy * 0.5
                        if (a[1] + a[3]) <= (b[1] + b[3]):
                            a[1] -= shift
                            a[3] -= shift
                            b[1] += shift
                            b[3] += shift
                        else:
                            a[1] += shift
                            a[3] += shift
                            b[1] -= shift
                            b[3] -= shift
                    for r, pr in ((a, items[i]["panel_rect"]), (b, items[j]["panel_rect"])):
                        rw = r[2] - r[0]
                        rh = r[3] - r[1]
                        max_x0 = max(pr[0], pr[2] - rw)
                        max_y0 = max(pr[1], pr[3] - rh)
                        r[0] = max(pr[0], min(max_x0, r[0]))
                        r[1] = max(pr[1], min(max_y0, r[1]))
                        r[2] = min(pr[2], r[0] + rw)
                        r[3] = min(pr[3], r[1] + rh)
        if not moved:
            break

    return items


def _wrap_horizontal(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: float,
) -> tuple[list[str], bool]:
    """Return (lines, had_mid_word_break)."""
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean:
        return [], False

    has_spaces = " " in clean and not _is_cjk_text(clean)
    lines: list[str] = []
    had_break = False

    if has_spaces:
        words = clean.split(" ")
        cur = ""
        for word in words:
            trial = f"{cur} {word}".strip() if cur else word
            if draw.textlength(trial, font=font) <= max_width:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                if draw.textlength(word, font=font) <= max_width:
                    cur = word
                else:
                    # Fallback char wrap for extra-long single token
                    had_break = True
                    chunk = ""
                    for ch in word:
                        if draw.textlength(chunk + ch, font=font) <= max_width or not chunk:
                            chunk += ch
                        else:
                            lines.append(chunk)
                            chunk = ch
                    cur = chunk
        if cur:
            lines.append(cur)
    else:
        cur = ""
        for ch in clean:
            trial = cur + ch
            if draw.textlength(trial, font=font) <= max_width or not cur:
                cur = trial
            else:
                if ch in _NO_START_CHARS and len(cur) > 1:
                    lines.append(cur[:-1])
                    cur = cur[-1] + ch
                else:
                    lines.append(cur)
                    cur = ch
        if cur:
            lines.append(cur)
    return lines, had_break


def _layout_vertical_columns(text: str, max_chars_per_col: int) -> list[list[str]]:
    mapped = re.sub(r"\s+", "", text).translate(_VERTICAL_PUNCT_MAP)
    if not mapped:
        return []
    cols: list[list[str]] = []
    cur: list[str] = []
    for ch in mapped:
        if len(cur) >= max_chars_per_col and ch not in _NO_START_CHARS:
            cols.append(cur)
            cur = [ch]
        else:
            cur.append(ch)
    if cur:
        cols.append(cur)
    return cols


def _fit_horizontal(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: Path | None,
    inner_w: float,
    inner_h: float,
    min_px: int,
    max_px: int,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str], float, float]:
    lo, hi = min_px, max(min_px, max_px)
    best: tuple[Any, list[str], float, float] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        font = _load_font(font_path, mid)
        lines, had_mid_word_break = _wrap_horizontal(draw, text, font, inner_w)
        line_h = mid * 1.24
        total_h = line_h * max(1, len(lines))
        max_line_w = max((draw.textlength(ln, font=font) for ln in lines), default=0.0)
        if not had_mid_word_break and total_h <= inner_h and max_line_w <= inner_w * 1.02:
            best = (font, lines, line_h, float(mid))
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        font = _load_font(font_path, min_px)
        lines, _ = _wrap_horizontal(draw, text, font, inner_w)
        best = (font, lines, min_px * 1.2, float(min_px))
    return best


def _fit_vertical(
    text: str,
    font_path: Path | None,
    inner_w: float,
    inner_h: float,
    min_px: int,
    max_px: int,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[list[str]], float, float, float]:
    lo, hi = min_px, max(min_px, max_px)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        char_h = mid * 1.12
        col_w = mid * 1.28
        max_chars = max(2, int(inner_h // char_h))
        cols = _layout_vertical_columns(text, max_chars)
        total_w = len(cols) * col_w
        max_col_len = max((len(c) for c in cols), default=0)
        total_h = max_col_len * char_h
        if total_w <= inner_w and total_h <= inner_h * 1.04:
            best = (_load_font(font_path, mid), cols, col_w, char_h, float(mid))
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        char_h = min_px * 1.1
        col_w = min_px * 1.22
        max_chars = max(2, int(inner_h // char_h))
        cols = _layout_vertical_columns(text, max_chars)
        best = (_load_font(font_path, min_px), cols, col_w, char_h, float(min_px))
    return best


def _draw_beveled_rect(
    draw: ImageDraw.ImageDraw,
    rect: tuple[float, float, float, float],
    bevel: float,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int],
    width: int,
) -> None:
    x1, y1, x2, y2 = rect
    bv = min(bevel, (x2 - x1) * 0.22, (y2 - y1) * 0.22)
    pts = [
        (x1 + bv, y1),
        (x2 - bv, y1),
        (x2, y1 + bv),
        (x2, y2 - bv),
        (x2 - bv, y2),
        (x1 + bv, y2),
        (x1, y2 - bv),
        (x1, y1 + bv),
    ]
    draw.polygon(pts, fill=fill, outline=outline, width=width)


def _scale_panel_bboxes(
    panel_bboxes: list[list[int]] | None,
    src_size: tuple[int, int] | None,
    dst_w: int,
    dst_h: int,
) -> list[list[int]] | None:
    """Scale pixel panel_bboxes from source resolution into render canvas coordinates."""
    if not panel_bboxes:
        return None
    if src_size is None or src_size[0] <= 0 or src_size[1] <= 0:
        return panel_bboxes
    sw, sh = float(src_size[0]), float(src_size[1])
    if abs(sw - dst_w) < 1.0 and abs(sh - dst_h) < 1.0:
        return panel_bboxes
    sx = dst_w / sw
    sy = dst_h / sh
    scaled: list[list[int]] = []
    for pb in panel_bboxes:
        if len(pb) == 4:
            scaled.append(
                [
                    int(round(pb[0] * sx)),
                    int(round(pb[1] * sy)),
                    int(round(pb[2] * sx)),
                    int(round(pb[3] * sy)),
                ]
            )
    return scaled or None


def render_typeset_page_with_report(
    base_image_path: Path,
    bubbles: list[BubbleItem],
    target_language: str,
    output_path: Path,
    custom_font_path: str = "",
    source_image_path: Path | None = None,
    panel_bboxes: list[list[int]] | None = None,
    source_size: tuple[int, int] | None = None,
) -> tuple[Path, list[str]]:
    """Render supersampled anti-aliased bubbles and crisp multilingual text, reporting overflow_ids."""
    cjk_font, latin_font = discover_fonts(custom_font_path)
    resolved_bubbles = (
        snap_bubbles_to_source(source_image_path, bubbles)
        if source_image_path is not None and source_image_path.exists()
        else bubbles
    )

    eff_src_size = source_size
    if eff_src_size is None and source_image_path is not None and source_image_path.exists():
        with Image.open(source_image_path) as sim:
            eff_src_size = sim.size

    with Image.open(base_image_path) as im:
        base = im.convert("RGBA")

    img_w, img_h = base.size
    scaled_panels = _scale_panel_bboxes(panel_bboxes, eff_src_size, img_w, img_h)
    prepared = _prepare_bubble_rects(
        resolved_bubbles, target_language, img_w, img_h, panel_bboxes=scaled_panels
    )
    overflow_ids: list[str] = []

    if prepared:
        # 2x supersampled bubble vector shapes for razor-sharp anti-aliased borders.
        ss = 2
        stroke_w = max(2, round(img_w / 440)) * ss
        shadow_off = max(2, round(img_w / 500)) * ss
        bevel = max(8.0, img_w * 0.011) * ss
        for entry in prepared:
            b: BubbleItem = entry["bubble"]
            if b.bubble_type == "sfx":
                continue
            x1, y1, x2, y2 = entry["rect"]
            bw = x2 - x1
            bh = y2 - y1
            pad_px = max(6, round(img_w / 140)) + shadow_off // ss + stroke_w // ss
            px1 = max(0, int(x1) - pad_px)
            py1 = max(0, int(y1) - pad_px)
            px2 = min(img_w, int(x2) + pad_px + 2)
            py2 = min(img_h, int(y2) + pad_px + 2)
            patch_w = max(1, px2 - px1)
            patch_h = max(1, py2 - py1)

            patch_ss = Image.new("RGBA", (patch_w * ss, patch_h * ss), (0, 0, 0, 0))
            d_ss = ImageDraw.Draw(patch_ss)
            lx1 = (x1 - px1) * ss
            ly1 = (y1 - py1) * ss
            lx2 = (x2 - px1) * ss
            ly2 = (y2 - py1) * ss

            if b.bubble_type == "narration":
                _draw_beveled_rect(
                    d_ss,
                    (lx1 + shadow_off, ly1 + shadow_off, lx2 + shadow_off, ly2 + shadow_off),
                    bevel,
                    fill=(0, 0, 0, 38),
                    outline=(0, 0, 0, 0),
                    width=0,
                )
                _draw_beveled_rect(
                    d_ss,
                    (lx1, ly1, lx2, ly2),
                    bevel,
                    fill=(252, 252, 250, 246),
                    outline=(28, 30, 36, 248),
                    width=stroke_w,
                )
            elif b.bubble_type == "thought":
                d_ss.ellipse(
                    (lx1 + shadow_off, ly1 + shadow_off, lx2 + shadow_off, ly2 + shadow_off),
                    fill=(0, 0, 0, 30),
                )
                d_ss.ellipse(
                    (lx1, ly1, lx2, ly2),
                    fill=(255, 255, 255, 240),
                    outline=(74, 82, 96, 235),
                    width=max(2, stroke_w - 1),
                )
            else:
                d_ss.ellipse(
                    (lx1 + shadow_off, ly1 + shadow_off, lx2 + shadow_off, ly2 + shadow_off),
                    fill=(0, 0, 0, 36),
                )
                d_ss.ellipse(
                    (lx1, ly1, lx2, ly2),
                    fill=(255, 255, 255, 246),
                    outline=(22, 24, 28, 245),
                    width=stroke_w,
                )

            patch = patch_ss.resize((patch_w, patch_h), Image.Resampling.LANCZOS)
            base.alpha_composite(patch, dest=(px1, py1))

        draw = ImageDraw.Draw(base)
        ink = (18, 20, 24, 255)
        min_px = max(12, round(img_w / 82))
        max_px = max(min_px + 6, round(img_w / 28))

        for entry in prepared:
            b = entry["bubble"]
            text: str = entry["text"]
            vertical: bool = entry["vertical"]
            x1, y1, x2, y2 = entry["rect"]
            bw = x2 - x1
            bh = y2 - y1

            if b.bubble_type == "narration":
                pad_x, pad_y = bw * 0.11, bh * 0.10
            elif b.bubble_type == "sfx":
                pad_x, pad_y = 0.0, 0.0
            else:
                pad_x, pad_y = bw * 0.16, bh * 0.15

            inner_w = max(16.0, bw - pad_x * 2)
            inner_h = max(16.0, bh - pad_y * 2)
            font_path = cjk_font if (vertical or _is_cjk_text(text)) else latin_font

            if vertical:
                font, cols, col_w, char_h, px = _fit_vertical(
                    text, font_path, inner_w, inner_h, min_px=min_px, max_px=max_px
                )
                block_w = len(cols) * col_w
                max_col_len = max((len(c) for c in cols), default=0)
                block_h = max_col_len * char_h
                if block_w > inner_w * 1.06 or block_h > inner_h * 1.08:
                    overflow_ids.append(str(b.id))
                start_x = x1 + pad_x + (inner_w + block_w) * 0.5 - col_w * 0.5
                start_y = y1 + pad_y + (inner_h - block_h) * 0.5

                for c_idx, col in enumerate(cols):
                    col_x = start_x - c_idx * col_w
                    for r_idx, ch in enumerate(col):
                        ch_y = start_y + r_idx * char_h
                        draw.text(
                            (col_x, ch_y),
                            ch,
                            font=font,
                            fill=ink,
                            anchor="mt",
                        )
            else:
                font, lines, line_h, px = _fit_horizontal(
                    draw, text, font_path, inner_w, inner_h, min_px=min_px, max_px=max_px
                )
                block_h = line_h * len(lines)
                max_line_w = max((draw.textlength(ln, font=font) for ln in lines), default=0.0)
                if block_h > inner_h * 1.08 or max_line_w > inner_w * 1.08:
                    overflow_ids.append(str(b.id))
                cy_start = y1 + pad_y + (inner_h - block_h) * 0.5 + line_h * 0.5
                cx = (x1 + x2) * 0.5
                for l_idx, line in enumerate(lines):
                    ly = cy_start + l_idx * line_h
                    if b.bubble_type == "sfx":
                        draw.text(
                            (cx, ly),
                            line,
                            font=font,
                            fill=(255, 255, 255, 255),
                            stroke_width=max(2, round(px * 0.14)),
                            stroke_fill=ink,
                            anchor="mm",
                        )
                    else:
                        draw.text((cx, ly), line, font=font, fill=ink, anchor="mm")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".png.tmp")
    base.convert("RGB").save(tmp, format="PNG")
    os.replace(tmp, output_path)
    return output_path, overflow_ids


def render_typeset_page(
    base_image_path: Path,
    bubbles: list[BubbleItem],
    target_language: str,
    output_path: Path,
    custom_font_path: str = "",
    source_image_path: Path | None = None,
    panel_bboxes: list[list[int]] | None = None,
) -> Path:
    """Backward-compatible wrapper around ``render_typeset_page_with_report``."""
    out_path, _overflow = render_typeset_page_with_report(
        base_image_path=base_image_path,
        bubbles=bubbles,
        target_language=target_language,
        output_path=output_path,
        custom_font_path=custom_font_path,
        source_image_path=source_image_path,
        panel_bboxes=panel_bboxes,
    )
    return out_path
