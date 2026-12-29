"""Unified text-region discovery, glyph verification, open/borderless extraction, and composition."""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageFilter
from pydantic import BaseModel, Field

TextRegionKind = Literal[
    "speech",
    "thought",
    "narration",
    "screen_text",
    "sign",
    "sfx",
    "unknown",
]


class TextRegion(BaseModel):
    """Unified region contract shared by OCR/translation, overlay masking, and panel layout."""

    region_id: str
    kind: TextRegionKind = "speech"
    bbox: list[float]  # Normalized [x1, y1, x2, y2] in [0.0, 1.0]
    polygon: list[list[float]] = Field(default_factory=list)
    orientation: Literal["vertical", "horizontal", "unknown"] = "unknown"
    source_text: str | None = None
    owner_panel_ids: list[int] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    status: Literal["confirmed", "uncertain", "rejected"] = "confirmed"


class TextComposeResult(BaseModel):
    """Per-region accounting for text preservation / typesetting (replaces raw pasted_count)."""

    output_path: str
    preserved_ids: list[str] = Field(default_factory=list)
    typeset_ids: list[str] = Field(default_factory=list)
    unresolved_ids: list[str] = Field(default_factory=list)
    rejected_candidates: list[str] = Field(default_factory=list)
    overflow_ids: list[str] = Field(default_factory=list)
    complete: bool = True


def normalize_bbox_shared(
    raw_bbox: Any,
    *,
    min_w: float = 0.012,
    min_h: float = 0.012,
    max_area: float = 0.35,
) -> list[float] | None:
    """Single coordinate normalization contract for [x1, y1, x2, y2] (0..1000 or 0..1)."""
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
    if w < min_w or h < min_h or area > max_area:
        return None
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def box_iou(a: list[float], b: list[float]) -> float:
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


def box_containment(inner: list[float], outer: list[float]) -> float:
    """Fraction of ``inner``'s area covered by ``outer``."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_in = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_in


def has_text_glyph_clusters(
    gray_bytes: bytes,
    mask_bytes: bytes,
    rw: int,
    rh: int,
    *,
    dark_thresh: int = 145,
) -> bool:
    """Verify dark ink inside a candidate bubble mask forms compact glyph strokes (not curtain stripes).

    Rejects bright rectangles containing 1-2 long dark stripes/frames while accepting
    horizontal SMS bars, vertical CJK columns, and short exclamations.
    """
    if rw < 10 or rh < 10:
        return False
    total = rw * rh
    # Erode by 2px (4-neighbor check within radius 2) so the bubble outline itself is excluded.
    interior = bytearray(total)
    pad_edge = 2 if min(rw, rh) >= 20 else 1
    for y in range(pad_edge, rh - pad_edge):
        row = y * rw
        for x in range(pad_edge, rw - pad_edge):
            idx = row + x
            if mask_bytes[idx] <= 128:
                continue
            if (
                mask_bytes[idx - pad_edge] > 128
                and mask_bytes[idx + pad_edge] > 128
                and mask_bytes[idx - pad_edge * rw] > 128
                and mask_bytes[idx + pad_edge * rw] > 128
            ):
                interior[idx] = 1

    # Measure interior bounding span to classify stripe-length relative to text box.
    in_minx, in_maxx, in_miny, in_maxy = rw, 0, rh, 0
    in_area = 0
    for y in range(pad_edge, rh - pad_edge):
        row = y * rw
        for x in range(pad_edge, rw - pad_edge):
            if interior[row + x]:
                in_area += 1
                if x < in_minx:
                    in_minx = x
                if x > in_maxx:
                    in_maxx = x
                if y < in_miny:
                    in_miny = y
                if y > in_maxy:
                    in_maxy = y
    if in_area < 24:
        return False
    in_w = max(1, in_maxx - in_minx + 1)
    in_h = max(1, in_maxy - in_miny + 1)

    seen = bytearray(total)
    compact_count = 0
    compact_area = 0
    stripe_count = 0
    total_ink = 0

    for i in range(total):
        if not interior[i] or seen[i] or gray_bytes[i] >= dark_thresh:
            continue
        seen[i] = 1
        q: deque[int] = deque([i])
        y0, x0 = divmod(i, rw)
        minx = maxx = x0
        miny = maxy = y0
        c_area = 0
        while q:
            cur = q.popleft()
            c_area += 1
            cy, cx = divmod(cur, rw)
            if cx < minx:
                minx = cx
            if cx > maxx:
                maxx = cx
            if cy < miny:
                miny = cy
            if cy > maxy:
                maxy = cy
            for nx, ny in (
                (cx - 1, cy),
                (cx + 1, cy),
                (cx, cy - 1),
                (cx, cy + 1),
                (cx - 1, cy - 1),
                (cx + 1, cy - 1),
                (cx - 1, cy + 1),
                (cx + 1, cy + 1),
            ):
                if 0 <= nx < rw and 0 <= ny < rh:
                    ni = ny * rw + nx
                    if interior[ni] and not seen[ni] and gray_bytes[ni] < dark_thresh:
                        seen[ni] = 1
                        q.append(ni)

        if c_area < 2:
            continue
        total_ink += c_area
        cw = maxx - minx + 1
        ch = maxy - miny + 1
        aspect = max(cw / max(1.0, float(ch)), ch / max(1.0, float(cw)))
        spans_width = cw >= in_w * 0.72
        spans_height = ch >= in_h * 0.78
        is_long_stripe = (
            (spans_width and aspect >= 4.0)
            or (spans_height and aspect >= 4.0)
            or (aspect >= 6.5 and max(cw, ch) >= max(in_w, in_h) * 0.55)
        )
        if is_long_stripe:
            stripe_count += 1
        else:
            compact_count += 1
            compact_area += c_area

    if total_ink == 0:
        return False
    # Reject curtain/highlight boxes dominated by long decorative dark stripes with few/no glyphs.
    if stripe_count >= 1 and compact_count < 3:
        return False
    if compact_count >= 3 and (compact_area / float(total_ink)) >= 0.20:
        return True
    if compact_count >= 2 and stripe_count == 0:
        # Short exclamation / two-glyph bubble (e.g. "!?")
        return (total_ink / float(in_area)) >= 0.012
    return False


def detect_enclosed_bubble_candidates(
    source_path: Path,
    work_width: int = 560,
) -> list[dict[str, Any]]:
    """Detect enclosed white speech/SMS/narration bubbles across ALL orientations (pure Pillow).

    Accepts horizontal SMS bubbles (aspect ~0.10-0.30) as well as vertical CJK bubbles
    while rejecting halftone faces and long-stripe highlights via glyph-cluster checks.
    """
    with Image.open(source_path) as im:
        gray = im.convert("L")
        w, h = gray.size
        if w <= 0 or h <= 0:
            return []
        sw = min(work_width, w)
        sh = max(1, int(round(h * sw / w)))
        px = gray.resize((sw, sh), Image.Resampling.BILINEAR).tobytes()

    total_px = sw * sh
    white = [p >= 242 for p in px]
    visited = bytearray(total_px)
    q: deque[int] = deque()

    for x in range(sw):
        for y in (0, sh - 1):
            idx = y * sw + x
            if white[idx] and not visited[idx]:
                visited[idx] = 1
                q.append(idx)
    for y in range(sh):
        for x in (0, sw - 1):
            idx = y * sw + x
            if white[idx] and not visited[idx]:
                visited[idx] = 1
                q.append(idx)

    while q:
        cur = q.popleft()
        cy, cx = divmod(cur, sw)
        if cx > 0:
            ni = cur - 1
            if white[ni] and not visited[ni]:
                visited[ni] = 1
                q.append(ni)
        if cx + 1 < sw:
            ni = cur + 1
            if white[ni] and not visited[ni]:
                visited[ni] = 1
                q.append(ni)
        if cy > 0:
            ni = cur - sw
            if white[ni] and not visited[ni]:
                visited[ni] = 1
                q.append(ni)
        if cy + 1 < sh:
            ni = cur + sw
            if white[ni] and not visited[ni]:
                visited[ni] = 1
                q.append(ni)

    seen = bytearray(total_px)
    candidates: list[dict[str, Any]] = []
    min_bw = max(12, int(sw * 0.03))
    min_bh = max(10, int(sh * 0.014))
    min_area = max(200, int(total_px * 0.00055))
    max_bw = sw * 0.55
    max_bh = sh * 0.50

    for i in range(total_px):
        if not white[i] or visited[i] or seen[i]:
            continue
        seen[i] = 1
        cq: deque[int] = deque([i])
        cy0, cx0 = divmod(i, sw)
        minx = maxx = cx0
        miny = maxy = cy0
        area = 0
        comp_pts: list[int] = []
        while cq:
            cur = cq.popleft()
            area += 1
            comp_pts.append(cur)
            cy, cx = divmod(cur, sw)
            if cx < minx:
                minx = cx
            if cx > maxx:
                maxx = cx
            if cy < miny:
                miny = cy
            if cy > maxy:
                maxy = cy
            if cx > 0:
                ni = cur - 1
                if white[ni] and not visited[ni] and not seen[ni]:
                    seen[ni] = 1
                    cq.append(ni)
            if cx + 1 < sw:
                ni = cur + 1
                if white[ni] and not visited[ni] and not seen[ni]:
                    seen[ni] = 1
                    cq.append(ni)
            if cy > 0:
                ni = cur - sw
                if white[ni] and not visited[ni] and not seen[ni]:
                    seen[ni] = 1
                    cq.append(ni)
            if cy + 1 < sh:
                ni = cur + sw
                if white[ni] and not visited[ni] and not seen[ni]:
                    seen[ni] = 1
                    cq.append(ni)

        bw = maxx - minx + 1
        bh = maxy - miny + 1
        if bw < min_bw or bh < min_bh or area < min_area or bw >= max_bw or bh >= max_bh:
            continue
        aspect = bh / max(1.0, float(bw))
        if not (0.08 <= aspect <= 12.0):
            continue
        box_area = float(bw * bh)
        fill_ratio = area / box_area
        if fill_ratio < 0.46:
            continue

        dark = 0
        non_dark = 0
        pure_white = 0
        midtone = 0
        roi_gray = bytearray(bw * bh)
        roi_mask = bytearray(bw * bh)
        for yy in range(miny, maxy + 1):
            src_row = yy * sw
            dst_row = (yy - miny) * bw
            for xx in range(minx, maxx + 1):
                val = px[src_row + xx]
                roi_gray[dst_row + (xx - minx)] = val
                roi_mask[dst_row + (xx - minx)] = 255
                if val < 135:
                    dark += 1
                else:
                    non_dark += 1
                    if val >= 246:
                        pure_white += 1
                    elif 175 <= val < 240:
                        midtone += 1
        dark_ratio = dark / box_area
        pure_white_ratio = pure_white / max(1, non_dark)
        midtone_ratio = midtone / max(1, non_dark)
        if not (0.015 <= dark_ratio <= 0.46):
            continue

        glyph_ok = has_text_glyph_clusters(bytes(roi_gray), bytes(roi_mask), bw, bh)
        if not glyph_ok:
            continue

        candidates.append(
            {
                "bbox": [
                    round(minx / sw, 4),
                    round(miny / sh, 4),
                    round((maxx + 1) / sw, 4),
                    round((maxy + 1) / sh, 4),
                ],
                "fill_ratio": fill_ratio,
                "dark_ratio": dark_ratio,
                "pure_white_ratio": pure_white_ratio,
                "midtone_ratio": midtone_ratio,
                "area": area,
                "aspect": aspect,
                "glyph_ok": True,
            }
        )

    candidates.sort(key=lambda c: (c["bbox"][1], -c["bbox"][0]))
    return candidates


def _extract_largest_interior_white_component(
    px: bytes,
    rw: int,
    rh: int,
    *,
    seed_core: tuple[float, float, float, float] = (0.15, 0.15, 0.85, 0.85),
    sealed_edges: tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> tuple[bytearray | None, int]:
    """Find largest white component overlapping the core region, optionally sealing canvas-edge sides."""
    total = rw * rh
    visited = bytearray(total)
    best_mask: bytearray | None = None
    best_count = 0
    ix1 = max(0, int(rw * seed_core[0]))
    iy1 = max(0, int(rh * seed_core[1]))
    ix2 = min(rw, max(ix1 + 1, int(rw * seed_core[2])))
    iy2 = min(rh, max(iy1 + 1, int(rh * seed_core[3])))
    step = max(1, min(rw, rh) // 24)
    seal_left, seal_top, seal_right, seal_bottom = sealed_edges

    for y in range(iy1, iy2, step):
        row = y * rw
        for x in range(ix1, ix2, step):
            idx = row + x
            if visited[idx] or px[idx] < 246:
                continue
            comp_mask = bytearray(total)
            q: deque[int] = deque([idx])
            comp_mask[idx] = 1
            visited[idx] = 1
            cnt = 0
            while q:
                cur = q.popleft()
                cnt += 1
                cy, cx = divmod(cur, rw)
                if cx > 0 and not (seal_left and cx - 1 == 0):
                    ni = cur - 1
                    if not visited[ni] and px[ni] >= 242:
                        visited[ni] = 1
                        comp_mask[ni] = 1
                        q.append(ni)
                if cx + 1 < rw and not (seal_right and cx + 1 == rw - 1):
                    ni = cur + 1
                    if not visited[ni] and px[ni] >= 242:
                        visited[ni] = 1
                        comp_mask[ni] = 1
                        q.append(ni)
                if cy > 0 and not (seal_top and cy - 1 == 0):
                    ni = cur - rw
                    if not visited[ni] and px[ni] >= 242:
                        visited[ni] = 1
                        comp_mask[ni] = 1
                        q.append(ni)
                if cy + 1 < rh and not (seal_bottom and cy + 1 == rh - 1):
                    ni = cur + rw
                    if not visited[ni] and px[ni] >= 242:
                        visited[ni] = 1
                        comp_mask[ni] = 1
                        q.append(ni)
            if cnt > best_count:
                best_count = cnt
                best_mask = comp_mask
            if best_count >= int(total * 0.45):
                break
        if best_count >= int(total * 0.45):
            break
    return best_mask, best_count


def _fill_interior_holes(
    white_mask: bytearray,
    rw: int,
    rh: int,
    *,
    sealed_edges: tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> bytes:
    total = rw * rh
    exterior = bytearray(total)
    eq: deque[int] = deque()
    seal_left, seal_top, seal_right, seal_bottom = sealed_edges

    for x in range(rw):
        if not seal_top:
            idx = x
            if not white_mask[idx] and not exterior[idx]:
                exterior[idx] = 1
                eq.append(idx)
        if not seal_bottom:
            idx = (rh - 1) * rw + x
            if not white_mask[idx] and not exterior[idx]:
                exterior[idx] = 1
                eq.append(idx)
    for y in range(rh):
        if not seal_left:
            idx = y * rw
            if not white_mask[idx] and not exterior[idx]:
                exterior[idx] = 1
                eq.append(idx)
        if not seal_right:
            idx = y * rw + (rw - 1)
            if not white_mask[idx] and not exterior[idx]:
                exterior[idx] = 1
                eq.append(idx)

    while eq:
        cur = eq.popleft()
        cy, cx = divmod(cur, rw)
        if cx > 0:
            ni = cur - 1
            if not white_mask[ni] and not exterior[ni]:
                exterior[ni] = 1
                eq.append(ni)
        if cx + 1 < rw:
            ni = cur + 1
            if not white_mask[ni] and not exterior[ni]:
                exterior[ni] = 1
                eq.append(ni)
        if cy > 0:
            ni = cur - rw
            if not white_mask[ni] and not exterior[ni]:
                exterior[ni] = 1
                eq.append(ni)
        if cy + 1 < rh:
            ni = cur + rw
            if not white_mask[ni] and not exterior[ni]:
                exterior[ni] = 1
                eq.append(ni)

    return bytes(0 if exterior[i] else 255 for i in range(total))


def extract_bubble_mask_roi(
    gray_roi: Image.Image,
    *,
    require_glyphs: bool = True,
    sealed_edges: tuple[bool, bool, bool, bool] = (False, False, False, False),
    min_interior_dark: float = 0.024,
) -> Image.Image | None:
    """Build a hole-filled, purity- and glyph-verified mask for one speech/SMS bubble ROI.

    All purity, dark-ink density, and glyph-cluster checks run strictly on the
    PRE-DILATION interior mask so adjacent hair, panel borders, or shirt outlines
    can never fool verification into pasting empty artwork patches.
    """
    rw, rh = gray_roi.size
    if rw < 12 or rh < 12:
        return None
    px = gray_roi.tobytes()
    total = rw * rh

    white_mask, white_count = _extract_largest_interior_white_component(
        px, rw, rh, sealed_edges=sealed_edges
    )
    if white_mask is None:
        return None
    cov = white_count / float(total)
    if cov < 0.12 or cov > 0.96:
        return None

    filled_bytes = _fill_interior_holes(white_mask, rw, rh, sealed_edges=sealed_edges)
    filled_count = sum(1 for v in filled_bytes if v)
    filled_cov = filled_count / float(total)
    if filled_cov < 0.12 or filled_cov > 0.98:
        return None

    # 1. Purity check on PRE-DILATION filled_bytes (never post-MaxFilter!).
    non_dark_in = 0
    pure_white_in = 0
    midtone_in = 0
    for i in range(total):
        if filled_bytes[i] > 128:
            val = px[i]
            if val >= 135:
                non_dark_in += 1
                if val >= 246:
                    pure_white_in += 1
                elif 175 <= val < 240:
                    midtone_in += 1
    if non_dark_in < 16:
        return None
    if (midtone_in / float(non_dark_in)) > 0.058 or (pure_white_in / float(non_dark_in)) < 0.905:
        return None

    # 2. Eroded interior dark-ink density + glyph-cluster check on PRE-DILATION mask.
    erode_r = 1 if min(rw, rh) < 22 else max(2, min(8, min(rw, rh) // 26))
    eroded = bytearray(total)
    eroded_area = 0
    eroded_dark = 0
    for y in range(erode_r, rh - erode_r):
        row = y * rw
        for x in range(erode_r, rw - erode_r):
            idx = row + x
            if (
                filled_bytes[idx] > 128
                and filled_bytes[idx - erode_r] > 128
                and filled_bytes[idx + erode_r] > 128
                and filled_bytes[idx - erode_r * rw] > 128
                and filled_bytes[idx + erode_r * rw] > 128
            ):
                eroded[idx] = 255
                eroded_area += 1
                if px[idx] < 135:
                    eroded_dark += 1
    if require_glyphs:
        if eroded_area < 24:
            return None
        if (eroded_dark / float(eroded_area)) < min_interior_dark:
            return None
        if not has_text_glyph_clusters(px, bytes(eroded), rw, rh):
            return None

    # 3. Dilate & feather ONLY after purity + eroded-ink + glyph checks pass.
    mask = Image.frombytes("L", (rw, rh), filled_bytes)
    mask = mask.filter(ImageFilter.MaxFilter(size=5))
    mask = mask.filter(ImageFilter.GaussianBlur(radius=0.8))
    return mask


def extract_open_bubble_mask_roi(
    gray_roi: Image.Image,
    *,
    touches_left: bool = False,
    touches_top: bool = False,
    touches_right: bool = False,
    touches_bottom: bool = False,
) -> Image.Image | None:
    """Extract a speech bubble cut off by canvas border(s) without letting border flood-fill swallow it."""
    if not (touches_left or touches_top or touches_right or touches_bottom):
        return None
    return extract_bubble_mask_roi(
        gray_roi,
        require_glyphs=True,
        sealed_edges=(touches_left, touches_top, touches_right, touches_bottom),
    )


def extract_borderless_text_mask_roi(gray_roi: Image.Image) -> Image.Image | None:
    """Extract crisp dark text strokes on an unframed white background without pasting an opaque rectangle."""
    rw, rh = gray_roi.size
    if rw < 14 or rh < 14:
        return None
    px = gray_roi.tobytes()
    total = rw * rh
    non_dark = 0
    pure_white = 0
    midtone = 0
    for v in px:
        if v >= 135:
            non_dark += 1
            if v >= 242:
                pure_white += 1
            elif 175 <= v < 240:
                midtone += 1
    if non_dark < 16:
        return None
    if (pure_white / float(total)) < 0.76 or (midtone / float(non_dark)) > 0.08:
        return None

    full_mask = bytes([255]) * total
    if not has_text_glyph_clusters(px, full_mask, rw, rh):
        return None

    # Build tight mask strictly around dark glyph ink + small readable white halo.
    ink_bytes = bytearray(total)
    for i in range(total):
        if px[i] < 145:
            ink_bytes[i] = 255
    if sum(1 for v in ink_bytes if v) < 12:
        return None
    mask = Image.frombytes("L", (rw, rh), bytes(ink_bytes))
    halo_size = 7 if max(rw, rh) >= 80 else 5
    mask = mask.filter(ImageFilter.MaxFilter(size=halo_size))
    mask = mask.filter(ImageFilter.GaussianBlur(radius=0.8))
    return mask


def detect_confirmed_bubble_overlays(
    source_path: Path,
    *,
    min_interior_dark: float = 0.032,
) -> list[dict[str, Any]]:
    """Return strictly verified enclosed bubble regions safe to mask as confirmed layout overlays."""
    cands = detect_enclosed_bubble_candidates(source_path)
    if not cands:
        return []
    confirmed: list[dict[str, Any]] = []
    with Image.open(source_path) as im:
        gray = im.convert("L")
        img_w, img_h = gray.size
        for c in cands:
            bx = c["bbox"]
            x1 = int(bx[0] * img_w)
            y1 = int(bx[1] * img_h)
            x2 = int(bx[2] * img_w)
            y2 = int(bx[3] * img_h)
            bw = x2 - x1
            bh = y2 - y1
            if bw < 14 or bh < 12:
                continue
            pad_x = max(6, int(round(bw * 0.04)))
            pad_y = max(6, int(round(bh * 0.04)))
            rx1 = max(0, x1 - pad_x)
            ry1 = max(0, y1 - pad_y)
            rx2 = min(img_w, x2 + pad_x)
            ry2 = min(img_h, y2 + pad_y)
            roi = gray.crop((rx1, ry1, rx2, ry2))
            mask = extract_bubble_mask_roi(
                roi,
                require_glyphs=True,
                min_interior_dark=min_interior_dark,
            )
            if mask is not None:
                confirmed.append(
                    {
                        "region_id": f"enclosed_{len(confirmed) + 1}",
                        "bbox": list(bx),
                        "confirmed": True,
                    }
                )
    return confirmed


def _is_invalid_container_seed(
    bx: list[float],
    panel_norm_bboxes: list[list[float]] | None = None,
) -> bool:
    """Reject bogus full-panel/oversized seeds (like 004.jpg's 4 panel-sized bubble_boxes)."""
    area = max(0.0, bx[2] - bx[0]) * max(0.0, bx[3] - bx[1])
    if area >= 0.18:
        return True
    if panel_norm_bboxes:
        for pb in panel_norm_bboxes:
            if box_iou(bx, pb) >= 0.55:
                return True
    return False


def _normalize_panel_bboxes(
    panel_bboxes: list[list[int]] | list[list[float]] | None,
    img_w: int,
    img_h: int,
) -> list[list[float]]:
    if not panel_bboxes or img_w <= 0 or img_h <= 0:
        return []
    out: list[list[float]] = []
    for raw in panel_bboxes:
        if len(raw) != 4:
            continue
        vals = [float(v) for v in raw]
        if max(abs(v) for v in vals) > 1.5:
            out.append([vals[0] / img_w, vals[1] / img_h, vals[2] / img_w, vals[3] / img_h])
        else:
            out.append(vals)
    return out


def associate_seeds_and_candidates(
    seed_boxes: list[list[float]] | None,
    candidates_meta: list[dict[str, Any]],
    *,
    panel_norm_bboxes: list[list[float]] | None = None,
    seeds_are_explicit: bool = False,
) -> tuple[list[tuple[int | None, dict[str, Any]]], list[int]]:
    """Constrained seed-to-candidate association (NO blind auto-supplement pasting!).

    - Rejects oversized/full-panel invalid container seeds before matching.
    - When ``seed_boxes`` are provided, NEVER pastes unseeded white blobs (eliminating white
      manga face paste-overs).
    - A single valid coarse seed may still match multiple verified SMS bubbles inside it.
    """
    matched: list[tuple[int | None, dict[str, Any]]] = []
    used_cands: set[int] = set()
    unmatched_seeds: list[int] = []

    if seed_boxes:
        for s_idx, raw_box in enumerate(seed_boxes):
            bx = normalize_bbox_shared(raw_box)
            if bx is None:
                continue
            if not seeds_are_explicit and _is_invalid_container_seed(bx, panel_norm_bboxes):
                # Bogus full-panel seed: NEVER authorize white blobs inside it!
                continue
            bcx = (bx[0] + bx[2]) * 0.5
            bcy = (bx[1] + bx[3]) * 0.5
            hits: list[int] = []
            for c_idx, cand in enumerate(candidates_meta):
                if c_idx in used_cands:
                    continue
                cb = cand["bbox"]
                iou = box_iou(bx, cb)
                cont_in = box_containment(cb, bx)
                ccx = (cb[0] + cb[2]) * 0.5
                ccy = (cb[1] + cb[3]) * 0.5
                center_in = (cb[0] <= bcx <= cb[2] and cb[1] <= bcy <= cb[3]) or (
                    bx[0] <= ccx <= bx[2] and bx[1] <= ccy <= bx[3]
                )
                if cont_in >= 0.55 or iou >= 0.15 or (center_in and iou >= 0.08):
                    hits.append(c_idx)
            if hits:
                for c_idx in hits:
                    used_cands.add(c_idx)
                    matched.append((s_idx, candidates_meta[c_idx]))
            else:
                overlaps_used = any(
                    box_iou(bx, candidates_meta[c_idx]["bbox"]) >= 0.15
                    or box_containment(candidates_meta[c_idx]["bbox"], bx) >= 0.55
                    for c_idx in used_cands
                )
                if not overlaps_used:
                    unmatched_seeds.append(s_idx)

        # When seeds are non-explicit, rescue unmatched enclosed glyph-bearing candidates
        # and delegate strict full-resolution purity validation to extract_bubble_mask_roi()
        # (avoids blurry 560px downscale dropping clean CJK or gray-screen SMS bubbles).
        if not seeds_are_explicit:
            for c_idx, cand in enumerate(candidates_meta):
                if c_idx in used_cands:
                    continue
                cb = cand["bbox"]
                area = (cb[2] - cb[0]) * (cb[3] - cb[1])
                if not (
                    cand.get("glyph_ok", False)
                    and cand["fill_ratio"] >= 0.56
                    and 0.015 <= cand["dark_ratio"] <= 0.42
                    and 0.10 <= cand["aspect"] <= 10.0
                    and area >= 0.0035
                ):
                    continue
                if any(box_iou(cb, candidates_meta[u]["bbox"]) >= 0.15 for u in used_cands):
                    continue
                used_cands.add(c_idx)
                matched.append((None, cand))
    else:
        for cand in candidates_meta:
            if (
                cand.get("glyph_ok", False)
                and cand["fill_ratio"] >= 0.62
                and cand["pure_white_ratio"] >= 0.85
                and cand["midtone_ratio"] <= 0.08
                and 0.03 <= cand["dark_ratio"] <= 0.36
                and 0.10 <= cand["aspect"] <= 10.0
            ):
                matched.append((None, cand))

    return matched, unmatched_seeds


def composite_verified_source_regions(
    source_path: Path,
    base_image_path: Path,
    output_path: Path,
    *,
    seed_boxes: list[list[float]] | None = None,
    seed_ids: list[str] | None = None,
    seeds_are_explicit: bool = False,
    panel_bboxes: list[list[int]] | list[list[float]] | None = None,
) -> TextComposeResult:
    """Preserve verified source dialogue/SMS/open/borderless text regions with per-region accounting."""
    with Image.open(source_path) as src_im, Image.open(base_image_path) as base_im:
        src_rgba = src_im.convert("RGBA")
        base_rgba = base_im.convert("RGBA")

    img_w, img_h = src_rgba.size
    if base_rgba.size != (img_w, img_h):
        base_rgba = base_rgba.resize((img_w, img_h), Image.Resampling.LANCZOS)

    panel_norm = _normalize_panel_bboxes(panel_bboxes, img_w, img_h)
    candidates_meta = detect_enclosed_bubble_candidates(source_path)
    matched, unmatched_seeds = associate_seeds_and_candidates(
        seed_boxes,
        candidates_meta,
        panel_norm_bboxes=panel_norm,
        seeds_are_explicit=seeds_are_explicit,
    )

    src_gray = src_rgba.convert("L")
    preserved_ids: list[str] = []
    unresolved_ids: list[str] = []
    rejected_candidates: list[str] = []

    def _paste_roi(
        bx: list[float],
        mask_fn,
        *,
        clamp_edges: tuple[bool, bool, bool, bool] = (False, False, False, False),
        crop_bounds: tuple[int, int, int, int] | None = None,
    ) -> bool:
        x1 = int(bx[0] * img_w)
        y1 = int(bx[1] * img_h)
        x2 = int(bx[2] * img_w)
        y2 = int(bx[3] * img_h)
        bw = x2 - x1
        bh = y2 - y1
        if bw < 14 or bh < 12:
            return False
        pad_x = max(6, int(round(bw * 0.04)))
        pad_y = max(6, int(round(bh * 0.04)))
        c_left, c_top, c_right, c_bottom = clamp_edges
        bound_l, bound_t, bound_r, bound_b = crop_bounds or (0, 0, img_w, img_h)
        rx1 = bound_l if c_left else max(0, x1 - pad_x)
        ry1 = bound_t if c_top else max(0, y1 - pad_y)
        rx2 = bound_r if c_right else min(img_w, x2 + pad_x)
        ry2 = bound_b if c_bottom else min(img_h, y2 + pad_y)
        if rx2 - rx1 < 12 or ry2 - ry1 < 12:
            return False
        mask = mask_fn(src_gray.crop((rx1, ry1, rx2, ry2)), rx1, ry1, rx2, ry2)
        if mask is None:
            return False
        roi = src_rgba.crop((rx1, ry1, rx2, ry2)).copy()
        roi.putalpha(mask)
        base_rgba.alpha_composite(roi, dest=(rx1, ry1))
        return True

    for order, (s_idx, cand) in enumerate(matched):
        base_label = (
            seed_ids[s_idx]
            if (s_idx is not None and seed_ids and s_idx < len(seed_ids))
            else f"auto_{order + 1}"
        )
        ok = _paste_roi(
            cand["bbox"],
            (
                (lambda roi, *_: extract_bubble_mask_roi(roi, require_glyphs=True, min_interior_dark=0.032))
                if s_idx is None
                else (lambda roi, *_: extract_bubble_mask_roi(roi, require_glyphs=True))
            ),
        )
        if ok:
            preserved_ids.append(base_label)
        else:
            rejected_candidates.append(base_label)

    # Rescue unmatched seeds that touch page OR internal panel borders (open bubbles).
    for s_idx in unmatched_seeds:
        if not seed_boxes or s_idx >= len(seed_boxes):
            continue
        bx = normalize_bbox_shared(seed_boxes[s_idx])
        if bx is None:
            continue
        label = seed_ids[s_idx] if (seed_ids and s_idx < len(seed_ids)) else f"seed_{s_idx + 1}"
        near_left = bx[0] <= 0.045
        near_top = bx[1] <= 0.045
        near_right = bx[2] >= 0.955
        near_bottom = bx[3] >= 0.955
        bound_l, bound_t, bound_r, bound_b = 0, 0, img_w, img_h

        # Also check proximity to any owning internal panel frame border!
        if panel_norm and not (near_left or near_top or near_right or near_bottom):
            bcx = (bx[0] + bx[2]) * 0.5
            bcy = (bx[1] + bx[3]) * 0.5
            for pb in panel_norm:
                if pb[0] - 0.02 <= bcx <= pb[2] + 0.02 and pb[1] - 0.02 <= bcy <= pb[3] + 0.02:
                    if abs(bx[0] - pb[0]) <= 0.028:
                        near_left = True
                        bound_l = max(0, int(pb[0] * img_w))
                    if abs(bx[1] - pb[1]) <= 0.028:
                        near_top = True
                        bound_t = max(0, int(pb[1] * img_h))
                    if abs(bx[2] - pb[2]) <= 0.028:
                        near_right = True
                        bound_r = min(img_w, int(pb[2] * img_w))
                    if abs(bx[3] - pb[3]) <= 0.028:
                        near_bottom = True
                        bound_b = min(img_h, int(pb[3] * img_h))
                    break

        ok = False
        if near_left or near_top or near_right or near_bottom:
            ok = _paste_roi(
                bx,
                lambda roi, *_: extract_open_bubble_mask_roi(
                    roi,
                    touches_left=near_left,
                    touches_top=near_top,
                    touches_right=near_right,
                    touches_bottom=near_bottom,
                ),
                clamp_edges=(near_left, near_top, near_right, near_bottom),
                crop_bounds=(bound_l, bound_t, bound_r, bound_b),
            )
        if not ok:
            box_area = (bx[2] - bx[0]) * (bx[3] - bx[1])
            if seeds_are_explicit:
                ok = _paste_roi(bx, lambda roi, *_: extract_borderless_text_mask_roi(roi))
            elif box_area <= 0.05:
                def _strict_borderless(roi: Image.Image, *_) -> Image.Image | None:
                    px = roi.tobytes()
                    non_dark = 0
                    pure_w = 0
                    mid = 0
                    for v in px:
                        if v >= 135:
                            non_dark += 1
                            if v >= 246:
                                pure_w += 1
                            elif 175 <= v < 240:
                                mid += 1
                    if non_dark < 16 or (pure_w / float(non_dark)) < 0.86 or (mid / float(non_dark)) > 0.05:
                        return None
                    return extract_borderless_text_mask_roi(roi)

                ok = _paste_roi(bx, _strict_borderless)
        if ok:
            preserved_ids.append(label)
        elif seeds_are_explicit:
            unresolved_ids.append(label)
        else:
            rejected_candidates.append(label)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".png.tmp")
    base_rgba.convert("RGB").save(tmp, format="PNG")
    os.replace(tmp, output_path)

    expected_explicit = len(seed_boxes or []) if seeds_are_explicit else 0
    is_complete = (
        len(unresolved_ids) == 0
        and (expected_explicit == 0 or len(preserved_ids) > 0)
    )
    return TextComposeResult(
        output_path=str(output_path),
        preserved_ids=preserved_ids,
        unresolved_ids=unresolved_ids,
        rejected_candidates=rejected_candidates,
        complete=is_complete,
    )


def compose_page_text(
    *,
    source_path: Path | None,
    base_image_path: Path,
    output_path: Path,
    bubbles: list[Any],
    seed_boxes: list[list[float]] | None,
    target_language: str,
    text_mode: str,
    same_language: bool,
    bubbles_user_edited: bool = False,
    custom_font_path: str = "",
    panel_bboxes: list[list[int]] | None = None,
) -> TextComposeResult:
    """Single authoritative text composition entry point for retypeset, render, repair, and candidates."""
    from .typesetter import render_typeset_page_with_report

    if text_mode == "clean_textless":
        if base_image_path.resolve() != output_path.resolve():
            output_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = output_path.with_suffix(".png.tmp")
            tmp.write_bytes(base_image_path.read_bytes())
            os.replace(tmp, output_path)
        return TextComposeResult(output_path=str(output_path), complete=True)

    render_bubbles = [b for b in bubbles if getattr(b, "render", True) and getattr(b, "bubble_type", "") != "sfx"]
    any_user_edited = bubbles_user_edited or any(bool(getattr(b, "user_edited", False)) for b in render_bubbles)
    src_ok = source_path is not None and source_path.exists() and base_image_path.resolve() != source_path.resolve()

    use_preserve = src_ok and (
        text_mode == "preserve_original_bubbles"
        or (same_language and not any_user_edited)
        or (same_language and any(not bool(getattr(b, "user_edited", False)) for b in render_bubbles))
    )

    if use_preserve and source_path is not None:
        # Preserve only non-edited bubbles from source pixels; typeset ONLY edited/missing ones!
        if same_language and any_user_edited and render_bubbles:
            preserve_bubbles = [b for b in render_bubbles if not bool(getattr(b, "user_edited", False))]
            typeset_bubbles = [b for b in render_bubbles if bool(getattr(b, "user_edited", False))]
            # If whole-page legacy flag was set without per-bubble flags, typeset all bubbles.
            if bubbles_user_edited and not typeset_bubbles:
                typeset_bubbles = list(render_bubbles)
                preserve_bubbles = []
        else:
            preserve_bubbles = list(render_bubbles)
            typeset_bubbles = []

        if preserve_bubbles or not typeset_bubbles:
            eff_seeds = (
                [list(b.bbox) for b in preserve_bubbles]
                if preserve_bubbles
                else (list(seed_boxes) if seed_boxes else None)
            )
            eff_ids = (
                [str(b.id) for b in preserve_bubbles]
                if preserve_bubbles
                else [f"seed_{i + 1}" for i in range(len(eff_seeds or []))]
            )
            res = composite_verified_source_regions(
                source_path=source_path,
                base_image_path=base_image_path,
                output_path=output_path,
                seed_boxes=eff_seeds,
                seed_ids=eff_ids,
                seeds_are_explicit=bool(preserve_bubbles),
                panel_bboxes=panel_bboxes,
            )
            # Recover ONLY unresolved regions that carry real BubbleItem text (mixed-success safety!).
            recover_bubbles = list(typeset_bubbles)
            if res.unresolved_ids and preserve_bubbles:
                unres_set = set(res.unresolved_ids)
                for b in preserve_bubbles:
                    if str(b.id) in unres_set and b.text_for_language(target_language):
                        recover_bubbles.append(b)
            if recover_bubbles:
                _, overflow_ids = render_typeset_page_with_report(
                    base_image_path=output_path,
                    bubbles=recover_bubbles,
                    target_language=target_language,
                    output_path=output_path,
                    custom_font_path=custom_font_path,
                    source_image_path=None,
                    panel_bboxes=panel_bboxes,
                    source_size=Image.open(source_path).size if src_ok else None,
                )
                recovered_ids = [str(b.id) for b in recover_bubbles]
                remaining_unresolved = [rid for rid in res.unresolved_ids if rid not in set(recovered_ids)]
                return TextComposeResult(
                    output_path=str(output_path),
                    preserved_ids=res.preserved_ids,
                    typeset_ids=recovered_ids,
                    unresolved_ids=remaining_unresolved,
                    rejected_candidates=res.rejected_candidates,
                    overflow_ids=overflow_ids,
                    complete=(not remaining_unresolved and not overflow_ids),
                )
            return res

    # Translated (or full user-edited) typesetting path.
    missing_trans = [
        str(b.id)
        for b in render_bubbles
        if target_language
        and target_language != "keep_original"
        and not same_language
        and not (b.translations.get(target_language) or "").strip()
    ]
    src_size = None
    if source_path is not None and source_path.exists():
        with Image.open(source_path) as sim:
            src_size = sim.size

    _out, overflow_ids = render_typeset_page_with_report(
        base_image_path=base_image_path,
        bubbles=bubbles,
        target_language=target_language,
        output_path=output_path,
        custom_font_path=custom_font_path,
        source_image_path=source_path if (source_path and source_path.exists()) else None,
        panel_bboxes=panel_bboxes,
        source_size=src_size,
    )
    return TextComposeResult(
        output_path=str(output_path),
        typeset_ids=[str(b.id) for b in render_bubbles],
        unresolved_ids=missing_trans,
        overflow_ids=overflow_ids,
        complete=(not missing_trans and not overflow_ids),
    )
