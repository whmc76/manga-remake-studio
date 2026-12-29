"""Deterministic overlay-aware manga panel splitter, safe RenderGroup grouper, and re-compositor."""

from __future__ import annotations

import io
import os
from collections import deque
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from .artifacts import sha256_file

DETECTOR_VERSION = "v2_overlay_safe"


class DetectedPanel(BaseModel):
    """Exact pixel and normalized bounding box of one story panel or render group."""

    panel_index: int
    bbox: list[int]  # [x1, y1, x2, y2] in original image pixel coords
    norm_bbox: list[float]  # [x1, y1, x2, y2] in [0.0, 1.0]


class PanelRegion(BaseModel):
    panel_index: int
    bbox: list[int]
    norm_bbox: list[float]
    is_inset: bool = False


class OverlayRegion(BaseModel):
    region_id: str
    bbox: list[float]  # normalized [x1, y1, x2, y2]
    confirmed: bool = False


class RenderGroup(BaseModel):
    group_index: int
    panel_indices: list[int] = Field(default_factory=list)
    bbox: list[int]
    norm_bbox: list[float]
    reason: str = "independent"


class BoundaryIssue(BaseModel):
    axis: Literal["horizontal", "vertical"]
    position_px: int
    reason: Literal["foreground_bridge", "extreme_aspect", "non_rectangular"]
    detail: str = ""


class PageLayout(BaseModel):
    """Persistable layout contract shared by planning, rendering, auditing, and repair."""

    source_sha256: str = ""
    detector_version: str = DETECTOR_VERSION
    image_width: int = 0
    image_height: int = 0
    logical_panels: list[PanelRegion] = Field(default_factory=list)
    overlays: list[OverlayRegion] = Field(default_factory=list)
    render_groups: list[RenderGroup] = Field(default_factory=list)
    reading_order: list[int] = Field(default_factory=list)
    unresolved_boundaries: list[BoundaryIssue] = Field(default_factory=list)

    def as_detected_panels(self) -> list[DetectedPanel]:
        """Return safe RenderGroups projected as DetectedPanel for rendering."""
        return [
            DetectedPanel(
                panel_index=g.group_index,
                bbox=list(g.bbox),
                norm_bbox=list(g.norm_bbox),
            )
            for g in self.render_groups
        ]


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


def _has_foreground_bridge_horizontal(
    orig_bytes: bytes,
    overlay_mask: bytearray,
    img_w: int,
    img_h: int,
    x1: int,
    x2: int,
    y_start: int,
    y_end: int,
    dark_thresh: int = 215,
) -> bool:
    """Return True if ANY non-overlay dark/antialiased pixel bridges across horizontal gutter [y_start, y_end]."""
    band_top = max(0, y_start - 1)
    band_bot = min(img_h - 1, y_end)
    if band_bot <= band_top:
        return False
    # Fast scan: if no dark non-overlay pixels exist anywhere inside the gutter band, definitely safe!
    seeds: list[tuple[int, int]] = []
    any_dark = False
    for y in range(y_start, min(img_h, y_end)):
        row = y * img_w
        for x in range(x1, x2):
            idx = row + x
            if not overlay_mask[idx] and orig_bytes[idx] < dark_thresh:
                any_dark = True
                break
        if any_dark:
            break
    if not any_dark:
        return False

    # 8-connected BFS across the gutter band from near edge (band_top) to far edge (band_bot).
    # Catches straight, diagonal, and antialiased 1px-12px thin fingers, weapons, and hair!
    for x in range(x1, x2):
        idx = band_top * img_w + x
        if not overlay_mask[idx] and orig_bytes[idx] < dark_thresh:
            seeds.append((x, band_top))
    if not seeds:
        return False

    band_h = band_bot - band_top + 1
    span_w = x2 - x1
    visited = bytearray(span_w * band_h)
    q: deque[tuple[int, int]] = deque()
    for sx, sy in seeds:
        vi = (sy - band_top) * span_w + (sx - x1)
        visited[vi] = 1
        q.append((sx, sy))

    while q:
        cx, cy = q.popleft()
        if cy >= band_bot:
            return True
        for dy in (-1, 0, 1):
            ny = cy + dy
            if ny < band_top or ny > band_bot:
                continue
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = cx + dx
                if nx < x1 or nx >= x2:
                    continue
                vi = (ny - band_top) * span_w + (nx - x1)
                if visited[vi]:
                    continue
                oi = ny * img_w + nx
                if not overlay_mask[oi] and orig_bytes[oi] < dark_thresh:
                    visited[vi] = 1
                    q.append((nx, ny))
    return False


def _has_foreground_bridge_vertical(
    orig_bytes: bytes,
    overlay_mask: bytearray,
    img_w: int,
    img_h: int,
    y1: int,
    y2: int,
    x_start: int,
    x_end: int,
    dark_thresh: int = 215,
) -> bool:
    """Return True if ANY non-overlay dark/antialiased pixel bridges across vertical gutter [x_start, x_end]."""
    band_left = max(0, x_start - 1)
    band_right = min(img_w - 1, x_end)
    if band_right <= band_left:
        return False

    any_dark = False
    for y in range(y1, y2):
        row = y * img_w
        for x in range(x_start, min(img_w, x_end)):
            idx = row + x
            if not overlay_mask[idx] and orig_bytes[idx] < dark_thresh:
                any_dark = True
                break
        if any_dark:
            break
    if not any_dark:
        return False

    seeds: list[tuple[int, int]] = []
    for y in range(y1, y2):
        idx = y * img_w + band_left
        if not overlay_mask[idx] and orig_bytes[idx] < dark_thresh:
            seeds.append((band_left, y))
    if not seeds:
        return False

    band_w = band_right - band_left + 1
    span_h = y2 - y1
    visited = bytearray(band_w * span_h)
    q: deque[tuple[int, int]] = deque()
    for sx, sy in seeds:
        vi = (sy - y1) * band_w + (sx - band_left)
        visited[vi] = 1
        q.append((sx, sy))

    while q:
        cx, cy = q.popleft()
        if cx >= band_right:
            return True
        for dy in (-1, 0, 1):
            ny = cy + dy
            if ny < y1 or ny >= y2:
                continue
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = cx + dx
                if nx < band_left or nx > band_right:
                    continue
                vi = (ny - y1) * band_w + (nx - band_left)
                if visited[vi]:
                    continue
                oi = ny * img_w + nx
                if not overlay_mask[oi] and orig_bytes[oi] < dark_thresh:
                    visited[vi] = 1
                    q.append((nx, ny))
    return False


def _xy_cut_safe(
    orig_bytes: bytes,
    work_bytes: bytes,
    overlay_mask: bytearray,
    img_w: int,
    img_h: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    min_gutter_px: int,
    min_panel_w: int,
    min_panel_h: int,
    issues: list[BoundaryIssue],
    depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    trimmed = _trim_box(work_bytes, img_w, x1, y1, x2, y2)
    if trimmed is None:
        return []
    tx1, ty1, tx2, ty2 = trimmed
    tw = tx2 - tx1
    th = ty2 - ty1
    if tw < min_panel_w or th < min_panel_h or depth >= 6:
        return [(tx1, ty1, tx2, ty2)]

    # Candidate horizontal gutters on the overlay-masked working copy.
    row_white = [
        sum(1 for px in work_bytes[y * img_w + tx1 : y * img_w + tx2] if px >= 240) >= tw * 0.98
        for y in range(ty1, ty2)
    ]
    raw_h_gutters = _find_gutters(row_white, min_gutter_px, int(th * 0.08), int(th * 0.92))
    safe_h_gutters: list[tuple[int, int]] = []
    for gs, ge in raw_h_gutters:
        gy1 = ty1 + gs
        gy2 = ty1 + ge
        if _has_foreground_bridge_horizontal(orig_bytes, overlay_mask, img_w, img_h, tx1, tx2, gy1, gy2):
            issues.append(
                BoundaryIssue(
                    axis="horizontal",
                    position_px=gy1,
                    reason="foreground_bridge",
                    detail="non-overlay foreground crosses horizontal gutter",
                )
            )
            continue
        safe_h_gutters.append((gs, ge))

    if safe_h_gutters:
        bands: list[tuple[int, int, int, int]] = []
        cur_y = ty1
        for gs, ge in safe_h_gutters:
            by2 = ty1 + gs
            if by2 - cur_y >= min_panel_h:
                bands.extend(
                    _xy_cut_safe(
                        orig_bytes, work_bytes, overlay_mask, img_w, img_h,
                        tx1, cur_y, tx2, by2,
                        min_gutter_px, min_panel_w, min_panel_h, issues, depth + 1,
                    )
                )
            cur_y = ty1 + ge
        if ty2 - cur_y >= min_panel_h:
            bands.extend(
                _xy_cut_safe(
                    orig_bytes, work_bytes, overlay_mask, img_w, img_h,
                    tx1, cur_y, tx2, ty2,
                    min_gutter_px, min_panel_w, min_panel_h, issues, depth + 1,
                )
            )
        if len(bands) >= 2:
            return bands

    # Candidate vertical gutters on the overlay-masked working copy.
    col_white = [
        sum(1 for y in range(ty1, ty2) if work_bytes[y * img_w + x] >= 240) >= th * 0.98
        for x in range(tx1, tx2)
    ]
    raw_v_gutters = _find_gutters(col_white, min_gutter_px, int(tw * 0.08), int(tw * 0.92))
    safe_v_gutters: list[tuple[int, int]] = []
    for gs, ge in raw_v_gutters:
        gx1 = tx1 + gs
        gx2 = tx1 + ge
        if _has_foreground_bridge_vertical(orig_bytes, overlay_mask, img_w, img_h, ty1, ty2, gx1, gx2):
            issues.append(
                BoundaryIssue(
                    axis="vertical",
                    position_px=gx1,
                    reason="foreground_bridge",
                    detail="non-overlay foreground crosses vertical gutter",
                )
            )
            continue
        safe_v_gutters.append((gs, ge))

    if safe_v_gutters:
        cols_raw: list[tuple[int, int]] = []
        cur_x = tx1
        for gs, ge in safe_v_gutters:
            cx2 = tx1 + gs
            if cx2 - cur_x >= min_panel_w:
                cols_raw.append((cur_x, cx2))
            cur_x = tx1 + ge
        if tx2 - cur_x >= min_panel_w:
            cols_raw.append((cur_x, tx2))

        cols_out: list[tuple[int, int, int, int]] = []
        for cx1, cx2 in reversed(cols_raw):
            cols_out.extend(
                _xy_cut_safe(
                    orig_bytes, work_bytes, overlay_mask, img_w, img_h,
                    cx1, ty1, cx2, ty2,
                    min_gutter_px, min_panel_w, min_panel_h, issues, depth + 1,
                )
            )
        if len(cols_out) >= 2:
            return cols_out

    return [(tx1, ty1, tx2, ty2)]


def _aspect_ratio(bbox: list[int]) -> float:
    w = max(1.0, float(bbox[2] - bbox[0]))
    h = max(1.0, float(bbox[3] - bbox[1]))
    return max(w / h, h / w)


def _union_bbox(a: list[int], b: list[int]) -> list[int]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _build_render_groups(
    logical_panels: list[PanelRegion],
    orig_w: int,
    orig_h: int,
    max_aspect_ratio: float,
    issues: list[BoundaryIssue],
) -> list[RenderGroup]:
    """Merge ONLY affected extreme-aspect panels with closest neighbor instead of collapsing the whole page."""
    if len(logical_panels) <= 1:
        return [
            RenderGroup(
                group_index=1,
                panel_indices=[p.panel_index for p in logical_panels] or [1],
                bbox=[0, 0, orig_w, orig_h],
                norm_bbox=[0.0, 0.0, 1.0, 1.0],
                reason="full_page",
            )
        ]

    groups: list[dict[str, Any]] = [
        {
            "panel_indices": [p.panel_index],
            "bbox": list(p.bbox),
            "reason": "independent",
        }
        for p in logical_panels
    ]

    # Iteratively merge any group whose aspect ratio exceeds max_aspect_ratio with the neighbor
    # yielding the smallest union aspect ratio.
    changed = True
    while changed and len(groups) > 1:
        changed = False
        bad_idx = next((i for i, g in enumerate(groups) if _aspect_ratio(g["bbox"]) > max_aspect_ratio), None)
        if bad_idx is None:
            break
        bad = groups[bad_idx]
        best_j = None
        best_score = (9999.0, 999999999)
        for j, other in enumerate(groups):
            if j == bad_idx:
                continue
            ub = _union_bbox(bad["bbox"], other["bbox"])
            uar = _aspect_ratio(ub)
            uarea = (ub[2] - ub[0]) * (ub[3] - ub[1])
            score = (uar, uarea)
            if score < best_score:
                best_score = score
                best_j = j
        if best_j is None:
            break
        partner = groups[best_j]
        merged_bbox = _union_bbox(bad["bbox"], partner["bbox"])
        issues.append(
            BoundaryIssue(
                axis="horizontal" if (bad["bbox"][2] - bad["bbox"][0]) > (bad["bbox"][3] - bad["bbox"][1]) else "vertical",
                position_px=bad["bbox"][1],
                reason="extreme_aspect",
                detail=f"merged panels {bad['panel_indices']} + {partner['panel_indices']}",
            )
        )
        merged = {
            "panel_indices": sorted(set(bad["panel_indices"] + partner["panel_indices"])),
            "bbox": merged_bbox,
            "reason": "merged_extreme_aspect",
        }
        keep_idx = min(bad_idx, best_j)
        drop_idx = max(bad_idx, best_j)
        groups[keep_idx] = merged
        groups.pop(drop_idx)
        changed = True

    if len(groups) == 1 or any(_aspect_ratio(g["bbox"]) > max_aspect_ratio for g in groups):
        return [
            RenderGroup(
                group_index=1,
                panel_indices=[p.panel_index for p in logical_panels],
                bbox=[0, 0, orig_w, orig_h],
                norm_bbox=[0.0, 0.0, 1.0, 1.0],
                reason="full_page_fallback",
            )
        ]

    # Sort merged groups top-to-bottom, right-to-left (manga order).
    groups.sort(key=lambda g: (g["bbox"][1] // max(1, orig_h // 20), -g["bbox"][0]))
    out: list[RenderGroup] = []
    for idx, g in enumerate(groups, start=1):
        bx = g["bbox"]
        out.append(
            RenderGroup(
                group_index=idx,
                panel_indices=g["panel_indices"],
                bbox=bx,
                norm_bbox=[
                    round(bx[0] / orig_w, 4),
                    round(bx[1] / orig_h, 4),
                    round(bx[2] / orig_w, 4),
                    round(bx[3] / orig_h, 4),
                ],
                reason=g["reason"],
            )
        )
    return out


def detect_page_layout(
    image_path: Path,
    *,
    confirmed_overlays: list[OverlayRegion | dict[str, Any]] | None = None,
    max_aspect_ratio: float = 3.0,
) -> PageLayout:
    """Detect logical panels, apply confirmed-only overlay masking, reject foreground bridges, and group safely."""
    src_sha = sha256_file(image_path) if image_path.exists() else ""
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size
        work_w = min(900, orig_w)
        scale = work_w / float(orig_w)
        work_h = max(1, round(orig_h * scale))
        gray = im.convert("L").resize((work_w, work_h), Image.Resampling.BILINEAR)
        orig_bytes = gray.tobytes()

    # Build overlay mask ONLY from explicitly confirmed text overlays (never unknown/unverified boxes).
    overlay_objs: list[OverlayRegion] = []
    overlay_mask = bytearray(work_w * work_h)
    work_arr = bytearray(orig_bytes)
    for raw_ov in confirmed_overlays or []:
        ov = raw_ov if isinstance(raw_ov, OverlayRegion) else OverlayRegion.model_validate(raw_ov)
        overlay_objs.append(ov)
        if not ov.confirmed or len(ov.bbox) != 4:
            continue
        ox1 = max(0, int(ov.bbox[0] * work_w))
        oy1 = max(0, int(ov.bbox[1] * work_h))
        ox2 = min(work_w, int(ov.bbox[2] * work_w))
        oy2 = min(work_h, int(ov.bbox[3] * work_h))
        for y in range(oy1, oy2):
            row = y * work_w
            for x in range(ox1, ox2):
                overlay_mask[row + x] = 1
                work_arr[row + x] = 255

    min_gutter_px = max(2, round(work_w * 0.0025))
    min_panel_w = max(24, round(work_w * 0.08))
    min_panel_h = max(24, round(work_h * 0.06))

    issues: list[BoundaryIssue] = []
    raw_boxes = _xy_cut_safe(
        orig_bytes,
        bytes(work_arr),
        overlay_mask,
        work_w,
        work_h,
        0,
        0,
        work_w,
        work_h,
        min_gutter_px=min_gutter_px,
        min_panel_w=min_panel_w,
        min_panel_h=min_panel_h,
        issues=issues,
    )

    kept = [
        (x1, y1, x2, y2)
        for (x1, y1, x2, y2) in raw_boxes
        if (x2 - x1) >= work_w * 0.08 and (y2 - y1) >= work_h * 0.06
    ]

    inv_x = orig_w / float(work_w)
    inv_y = orig_h / float(work_h)
    logical_panels: list[PanelRegion] = []
    for idx, (wx1, wy1, wx2, wy2) in enumerate(kept, start=1):
        ox1 = max(0, min(orig_w - 1, round(wx1 * inv_x)))
        oy1 = max(0, min(orig_h - 1, round(wy1 * inv_y)))
        ox2 = max(ox1 + 1, min(orig_w, round(wx2 * inv_x)))
        oy2 = max(oy1 + 1, min(orig_h, round(wy2 * inv_y)))
        area_frac = ((ox2 - ox1) * (oy2 - oy1)) / max(1.0, float(orig_w * orig_h))
        logical_panels.append(
            PanelRegion(
                panel_index=idx,
                bbox=[ox1, oy1, ox2, oy2],
                norm_bbox=[
                    round(ox1 / orig_w, 4),
                    round(oy1 / orig_h, 4),
                    round(ox2 / orig_w, 4),
                    round(oy2 / orig_h, 4),
                ],
                is_inset=(area_frac < 0.08),
            )
        )

    render_groups = _build_render_groups(logical_panels, orig_w, orig_h, max_aspect_ratio, issues)
    return PageLayout(
        source_sha256=src_sha,
        detector_version=DETECTOR_VERSION,
        image_width=orig_w,
        image_height=orig_h,
        logical_panels=logical_panels,
        overlays=overlay_objs,
        render_groups=render_groups,
        reading_order=[p.panel_index for p in logical_panels],
        unresolved_boundaries=issues,
    )


def detect_manga_panels(
    image_path: Path,
    max_aspect_ratio: float = 3.0,
    confirmed_overlays: list[OverlayRegion | dict[str, Any]] | None = None,
) -> list[DetectedPanel]:
    """Backward-compatible wrapper returning safe RenderGroups from ``detect_page_layout``."""
    layout = detect_page_layout(
        image_path,
        confirmed_overlays=confirmed_overlays,
        max_aspect_ratio=max_aspect_ratio,
    )
    return layout.as_detected_panels()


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
