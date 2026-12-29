"""Deterministic manga panel splitter (recursive XY-cut) and crisp page re-compositor."""

from __future__ import annotations

import io
import os
from pathlib import Path

from PIL import Image, ImageDraw
from pydantic import BaseModel


class DetectedPanel(BaseModel):
    """Exact pixel and normalized bounding box of one story panel."""

    panel_index: int
    bbox: list[int]  # [x1, y1, x2, y2] in original image pixel coords
    norm_bbox: list[float]  # [x1, y1, x2, y2] in [0.0, 1.0]


def _white_row_mask(gray_bytes: bytes, w: int, h: int, white_thresh: int = 240, min_ratio: float = 0.98) -> list[bool]:
    out: list[bool] = []
    min_white = w * min_ratio
    for y in range(h):
        row = gray_bytes[y * w : (y + 1) * w]
        cnt = sum(1 for px in row if px >= white_thresh)
        out.append(cnt >= min_white)
    return out


def _white_col_mask(gray_bytes: bytes, w: int, h: int, white_thresh: int = 240, min_ratio: float = 0.98) -> list[bool]:
    out: list[bool] = []
    min_white = h * min_ratio
    for x in range(w):
        cnt = sum(1 for y in range(h) if gray_bytes[y * w + x] >= white_thresh)
        out.append(cnt >= min_white)
    return out


def _find_gutters(mask: list[bool], min_len: int, start_limit: int, end_limit: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = max(0, start_limit)
    stop = min(n, end_limit)
    while i < stop:
        if mask[i]:
            j = i
            while j < stop and mask[j]:
                j += 1
            if (j - i) >= min_len:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _trim_box(
    gray_bytes: bytes,
    img_w: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    white_thresh: int = 242,
    min_ratio: float = 0.985,
) -> tuple[int, int, int, int] | None:
    rw = x2 - x1
    rh = y2 - y1
    if rw <= 2 or rh <= 2:
        return None
    while y1 < y2:
        row = gray_bytes[y1 * img_w + x1 : y1 * img_w + x2]
        if sum(1 for px in row if px >= white_thresh) >= rw * min_ratio:
            y1 += 1
        else:
            break
    while y2 > y1:
        row = gray_bytes[(y2 - 1) * img_w + x1 : (y2 - 1) * img_w + x2]
        if sum(1 for px in row if px >= white_thresh) >= rw * min_ratio:
            y2 -= 1
        else:
            break
    rh = y2 - y1
    if rh <= 2:
        return None
    while x1 < x2:
        if sum(1 for y in range(y1, y2) if gray_bytes[y * img_w + x1] >= white_thresh) >= rh * min_ratio:
            x1 += 1
        else:
            break
    while x2 > x1:
        if sum(1 for y in range(y1, y2) if gray_bytes[y * img_w + (x2 - 1)] >= white_thresh) >= rh * min_ratio:
            x2 -= 1
        else:
            break
    if (x2 - x1) <= 2 or (y2 - y1) <= 2:
        return None
    return (x1, y1, x2, y2)


def _xy_cut_recursive(
    gray_bytes: bytes,
    img_w: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    min_gutter_px: int,
    min_panel_w: int,
    min_panel_h: int,
    depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    trimmed = _trim_box(gray_bytes, img_w, x1, y1, x2, y2)
    if trimmed is None:
        return []
    tx1, ty1, tx2, ty2 = trimmed
    tw = tx2 - tx1
    th = ty2 - ty1
    if tw < min_panel_w or th < min_panel_h or depth >= 6:
        return [(tx1, ty1, tx2, ty2)]

    # Pass 1: strict 98% pure-white gutters (unchanged behavior for clean pages).
    def _split_at_ratio(white_ratio: float, min_g: int) -> list[tuple[int, int, int, int]] | None:
        thresh_px = 238 if white_ratio < 0.95 else 240
        row_white = [
            sum(1 for px in gray_bytes[y * img_w + tx1 : y * img_w + tx2] if px >= thresh_px) >= tw * white_ratio
            for y in range(ty1, ty2)
        ]
        h_gutters = _find_gutters(row_white, min_g, int(th * 0.08), int(th * 0.92))
        if h_gutters:
            bands: list[tuple[int, int, int, int]] = []
            cur_y = ty1
            for gs, ge in h_gutters:
                by2 = ty1 + gs
                if by2 - cur_y >= min_panel_h:
                    bands.extend(
                        _xy_cut_recursive(
                            gray_bytes, img_w, tx1, cur_y, tx2, by2,
                            min_gutter_px, min_panel_w, min_panel_h, depth + 1,
                        )
                    )
                cur_y = ty1 + ge
            if ty2 - cur_y >= min_panel_h:
                bands.extend(
                    _xy_cut_recursive(
                        gray_bytes, img_w, tx1, cur_y, tx2, ty2,
                        min_gutter_px, min_panel_w, min_panel_h, depth + 1,
                    )
                )
            if len(bands) >= 2:
                return bands

        col_white = [
            sum(1 for y in range(ty1, ty2) if gray_bytes[y * img_w + x] >= thresh_px) >= th * white_ratio
            for x in range(tx1, tx2)
        ]
        v_gutters = _find_gutters(col_white, min_g, int(tw * 0.08), int(tw * 0.92))
        if v_gutters:
            cols_raw: list[tuple[int, int]] = []
            cur_x = tx1
            for gs, ge in v_gutters:
                cx2 = tx1 + gs
                if cx2 - cur_x >= min_panel_w:
                    cols_raw.append((cur_x, cx2))
                cur_x = tx1 + ge
            if tx2 - cur_x >= min_panel_w:
                cols_raw.append((cur_x, tx2))

            cols_out: list[tuple[int, int, int, int]] = []
            for cx1, cx2 in reversed(cols_raw):
                cols_out.extend(
                    _xy_cut_recursive(
                        gray_bytes, img_w, cx1, ty1, cx2, ty2,
                        min_gutter_px, min_panel_w, min_panel_h, depth + 1,
                    )
                )
            if len(cols_out) >= 2:
                return cols_out
        return None

    strict = _split_at_ratio(0.98, min_gutter_px)
    if strict:
        return strict

    return [(tx1, ty1, tx2, ty2)]


def detect_manga_panels(image_path: Path, max_aspect_ratio: float = 3.0) -> list[DetectedPanel]:
    """Detect story panels via strict pure-white XY-cut gutters in manga reading order.

    Refuses to slice through overlapping limbs/ink (no relaxed gutter fallback) and
    falls back to a single full-page panel if any split panel would have an extreme
    aspect ratio (> max_aspect_ratio) that distorts anatomy in diffusion latents.
    """
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size
        work_w = min(900, orig_w)
        scale = work_w / float(orig_w)
        work_h = max(1, round(orig_h * scale))
        gray = im.convert("L").resize((work_w, work_h), Image.Resampling.BILINEAR)
        gray_bytes = gray.tobytes()

    min_gutter_px = max(2, round(work_w * 0.0025))
    min_panel_w = max(24, round(work_w * 0.14))
    min_panel_h = max(24, round(work_h * 0.09))

    raw_boxes = _xy_cut_recursive(
        gray_bytes,
        work_w,
        0,
        0,
        work_w,
        work_h,
        min_gutter_px=min_gutter_px,
        min_panel_w=min_panel_w,
        min_panel_h=min_panel_h,
    )

    # Filter thin decorative strips or edge page-number specks.
    kept = [
        (x1, y1, x2, y2)
        for (x1, y1, x2, y2) in raw_boxes
        if (x2 - x1) >= work_w * 0.14 and (y2 - y1) >= work_h * 0.09
    ]

    # Aspect-ratio safety guard: reject splits that yield ultra-thin strips distorting limbs/bodies.
    if len(kept) >= 2:
        inv_x_chk = orig_w / float(work_w)
        inv_y_chk = orig_h / float(work_h)
        for wx1, wy1, wx2, wy2 in kept:
            pw = max(1.0, (wx2 - wx1) * inv_x_chk)
            ph = max(1.0, (wy2 - wy1) * inv_y_chk)
            if max(pw / ph, ph / pw) > max_aspect_ratio:
                return [
                    DetectedPanel(
                        panel_index=1,
                        bbox=[0, 0, orig_w, orig_h],
                        norm_bbox=[0.0, 0.0, 1.0, 1.0],
                    )
                ]

    inv_x = orig_w / float(work_w)
    inv_y = orig_h / float(work_h)
    panels: list[DetectedPanel] = []
    for idx, (wx1, wy1, wx2, wy2) in enumerate(kept, start=1):
        ox1 = max(0, min(orig_w - 1, round(wx1 * inv_x)))
        oy1 = max(0, min(orig_h - 1, round(wy1 * inv_y)))
        ox2 = max(ox1 + 1, min(orig_w, round(wx2 * inv_x)))
        oy2 = max(oy1 + 1, min(orig_h, round(wy2 * inv_y)))
        panels.append(
            DetectedPanel(
                panel_index=idx,
                bbox=[ox1, oy1, ox2, oy2],
                norm_bbox=[
                    round(ox1 / orig_w, 4),
                    round(oy1 / orig_h, 4),
                    round(ox2 / orig_w, 4),
                    round(oy2 / orig_h, 4),
                ],
            )
        )
    return panels


def crop_panel(image_path: Path, panel: DetectedPanel) -> bytes:
    """Crop one panel from the original high-res image and return RGB PNG bytes."""
    x1, y1, x2, y2 = panel.bbox
    with Image.open(image_path) as im:
        rgb = im.convert("RGB").crop((x1, y1, x2, y2))
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue()


def composite_panels_to_page(
    original_page_path: Path,
    rendered_panels: list[tuple[DetectedPanel, bytes]],
    output_path: Path,
) -> Path:
    """Re-composite HQ-rendered panels onto a crisp clean white page with sharp dark borders."""
    with Image.open(original_page_path) as orig:
        page_w, page_h = orig.size

    canvas = Image.new("RGB", (page_w, page_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    border_w = max(3, round(page_w / 620))

    for panel, png_bytes in rendered_panels:
        x1, y1, x2, y2 = panel.bbox
        tw = max(1, x2 - x1)
        th = max(1, y2 - y1)
        with Image.open(io.BytesIO(png_bytes)) as pim:
            rgb = pim.convert("RGB")
            if rgb.size != (tw, th):
                rgb = rgb.resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(rgb, (x1, y1))
        draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline=(18, 20, 24), width=border_w)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".png.tmp")
    canvas.save(tmp, format="PNG")
    os.replace(tmp, output_path)
    return output_path
