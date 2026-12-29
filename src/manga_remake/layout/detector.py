"""Frame-topology + overlay-aware recursive manga panel detector (v3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from ..artifacts import compute_region_id, sha256_file
from .geometry import (
    BoundaryIssue,
    DetectedPanel,
    OverlayRegion,
    PageLayout,
    PanelRegion,
    RenderGroup,
    aspect_ratio,
    union_bbox,
)
from .segments import (
    find_frame_dividers_horizontal,
    find_frame_dividers_vertical,
    find_gutters,
    has_foreground_bridge_horizontal,
    has_foreground_bridge_vertical,
    trim_box,
)

DETECTOR_VERSION = "v3_frame_topology"


def _xy_cut_v3(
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
) -> list[tuple[int, int, int, int, str]]:
    trimmed = trim_box(work_bytes, img_w, x1, y1, x2, y2)
    if trimmed is None:
        return []
    tx1, ty1, tx2, ty2 = trimmed
    tw = tx2 - tx1
    th = ty2 - ty1
    if tw < min_panel_w or th < min_panel_h or depth >= 6:
        return [(tx1, ty1, tx2, ty2, "leaf")]

    # --- Path 1: Classic clean white gutters (strict 8-connected limb-bridge protection!) ---
    row_white = [
        sum(1 for px in work_bytes[y * img_w + tx1 : y * img_w + tx2] if px >= 240) >= tw * 0.96
        for y in range(ty1, ty2)
    ]
    raw_h_gutters = find_gutters(row_white, min_gutter_px, int(th * 0.08), int(th * 0.92))
    safe_h_gutters: list[tuple[int, int]] = []
    bridged_h_bands: list[tuple[int, int]] = []
    pad_x = min(20, max(4, int(tw * 0.04)))
    bx1 = tx1 + pad_x
    bx2 = tx2 - pad_x if tx2 - pad_x > bx1 else tx2
    for gs, ge in raw_h_gutters:
        gy1 = ty1 + gs
        gy2 = ty1 + ge
        if has_foreground_bridge_horizontal(orig_bytes, overlay_mask, img_w, img_h, bx1, bx2, gy1, gy2):
            bridged_h_bands.append((gy1, gy2))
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
        bands: list[tuple[int, int, int, int, str]] = []
        cur_y = ty1
        for gs, ge in safe_h_gutters:
            by2 = ty1 + gs
            if by2 - cur_y >= min_panel_h:
                bands.extend(
                    _xy_cut_v3(
                        orig_bytes, work_bytes, overlay_mask, img_w, img_h,
                        tx1, cur_y, tx2, by2,
                        min_gutter_px, min_panel_w, min_panel_h, issues, depth + 1,
                    )
                )
            cur_y = ty1 + ge
        if ty2 - cur_y >= min_panel_h:
            bands.extend(
                _xy_cut_v3(
                    orig_bytes, work_bytes, overlay_mask, img_w, img_h,
                    tx1, cur_y, tx2, ty2,
                    min_gutter_px, min_panel_w, min_panel_h, issues, depth + 1,
                )
            )
        if len(bands) >= 2:
            return bands

    col_white = [
        sum(1 for y in range(ty1, ty2) if work_bytes[y * img_w + x] >= 240) >= th * 0.96
        for x in range(tx1, tx2)
    ]
    raw_v_gutters = find_gutters(col_white, min_gutter_px, int(tw * 0.08), int(tw * 0.92))
    safe_v_gutters: list[tuple[int, int]] = []
    bridged_v_bands: list[tuple[int, int]] = []
    pad_y = min(20, max(4, int(th * 0.04)))
    by1 = ty1 + pad_y
    by2 = ty2 - pad_y if ty2 - pad_y > by1 else ty2
    for gs, ge in raw_v_gutters:
        gx1 = tx1 + gs
        gx2 = tx1 + ge
        if has_foreground_bridge_vertical(orig_bytes, overlay_mask, img_w, img_h, by1, by2, gx1, gx2):
            bridged_v_bands.append((gx1, gx2))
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

        cols_out: list[tuple[int, int, int, int, str]] = []
        for cx1, cx2 in reversed(cols_raw):
            cols_out.extend(
                _xy_cut_v3(
                    orig_bytes, work_bytes, overlay_mask, img_w, img_h,
                    cx1, ty1, cx2, ty2,
                    min_gutter_px, min_panel_w, min_panel_h, issues, depth + 1,
                )
            )
        if len(cols_out) >= 2:
            return cols_out

    # --- Path 2: Frame-topology soft dividers (requires crisp long black panel borders!) ---
    # Never triggers on unbordered white gutters with limb bridges (limbs lack >= 44% straight dark runs),
    # never overrides a bridged white gutter detected by Path 1, and checks the strictly interior
    # white band [d0+2, d1-2] so wide bridges (e.g. 12px/35px) that dip Path 1 below 96% white are caught
    # WITHOUT tripping on JPEG-antialiased border edges right next to d0/d1.
    def _filter_h_divs(cands: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
        out: list[tuple[int, int, float]] = []
        for d0, d1, sc in cands:
            if any(d1 >= b0 - 14 and d0 <= b1 + 14 for b0, b1 in bridged_h_bands):
                continue
            if d1 - d0 >= 6:
                iy1, iy2 = d0 + 2, d1 - 2
                tot = bright = 0
                for yy in range(iy1, iy2):
                    row = orig_bytes[yy * img_w + bx1 : yy * img_w + bx2]
                    tot += len(row)
                    bright += sum(1 for v in row if v >= 225)
                if tot > 0 and (bright / tot) >= 0.75:
                    if has_foreground_bridge_horizontal(orig_bytes, overlay_mask, img_w, img_h, bx1, bx2, iy1, iy2):
                        issues.append(
                            BoundaryIssue(
                                axis="horizontal",
                                position_px=d0,
                                reason="foreground_bridge",
                                detail="non-overlay foreground crosses bordered horizontal gutter",
                            )
                        )
                        continue
            out.append((d0, d1, sc))
        return out

    def _filter_v_divs(cands: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
        out: list[tuple[int, int, float]] = []
        for d0, d1, sc in cands:
            if any(d1 >= b0 - 14 and d0 <= b1 + 14 for b0, b1 in bridged_v_bands):
                continue
            if d1 - d0 >= 6:
                ix1, ix2 = d0 + 2, d1 - 2
                tot = bright = 0
                for yy in range(by1, by2):
                    for xx in range(ix1, ix2):
                        tot += 1
                        if orig_bytes[yy * img_w + xx] >= 225:
                            bright += 1
                if tot > 0 and (bright / tot) >= 0.75:
                    if has_foreground_bridge_vertical(orig_bytes, overlay_mask, img_w, img_h, by1, by2, ix1, ix2):
                        issues.append(
                            BoundaryIssue(
                                axis="vertical",
                                position_px=d0,
                                reason="foreground_bridge",
                                detail="non-overlay foreground crosses bordered vertical gutter",
                            )
                        )
                        continue
            out.append((d0, d1, sc))
        return out

    h_divs = _filter_h_divs(find_frame_dividers_horizontal(orig_bytes, img_w, tx1, ty1, tx2, ty2))
    v_divs = _filter_v_divs(find_frame_dividers_vertical(orig_bytes, img_w, tx1, ty1, tx2, ty2))

    h_best = max((d[2] for d in h_divs), default=0.0)
    v_best = max((d[2] for d in v_divs), default=0.0)

    def _apply_h_divs() -> list[tuple[int, int, int, int, str]]:
        if not h_divs:
            return []
        segs: list[tuple[int, int]] = []
        cur = ty1
        for d0, d1, _sc in h_divs:
            if d0 - cur >= min_panel_h:
                segs.append((cur, d0))
            cur = max(cur, d1)
        if ty2 - cur >= min_panel_h:
            segs.append((cur, ty2))
        if len(segs) < 2:
            return []
        out: list[tuple[int, int, int, int, str]] = []
        for sy1, sy2 in segs:
            sub = _xy_cut_v3(
                orig_bytes, work_bytes, overlay_mask, img_w, img_h,
                tx1, sy1, tx2, sy2,
                min_gutter_px, min_panel_w, min_panel_h, issues, depth + 1,
            )
            out.extend((a, b, c, d, "frame_divider" if e == "leaf" else e) for (a, b, c, d, e) in sub)
        return out

    def _apply_v_divs() -> list[tuple[int, int, int, int, str]]:
        if not v_divs:
            return []
        segs: list[tuple[int, int]] = []
        cur = tx1
        for d0, d1, _sc in v_divs:
            if d0 - cur >= min_panel_w:
                segs.append((cur, d0))
            cur = max(cur, d1)
        if tx2 - cur >= min_panel_w:
            segs.append((cur, tx2))
        if len(segs) < 2:
            return []
        out: list[tuple[int, int, int, int, str]] = []
        for sx1, sx2 in reversed(segs):
            sub = _xy_cut_v3(
                orig_bytes, work_bytes, overlay_mask, img_w, img_h,
                sx1, ty1, sx2, ty2,
                min_gutter_px, min_panel_w, min_panel_h, issues, depth + 1,
            )
            out.extend((a, b, c, d, "frame_divider" if e == "leaf" else e) for (a, b, c, d, e) in sub)
        return out

    if h_divs or v_divs:
        if h_best >= v_best:
            res = _apply_h_divs()
            if len(res) >= 2:
                return res
            res = _apply_v_divs()
            if len(res) >= 2:
                return res
        else:
            res = _apply_v_divs()
            if len(res) >= 2:
                return res
            res = _apply_h_divs()
            if len(res) >= 2:
                return res

    return [(tx1, ty1, tx2, ty2, "clean_gutter")]


def _sort_manga_order(panels: list[PanelRegion], orig_h: int) -> list[PanelRegion]:
    """Deterministic top-to-bottom row-band, right-to-left manga reading order."""
    band_h = max(1, orig_h // 14)
    return sorted(panels, key=lambda p: (p.bbox[1] // band_h, -p.bbox[0]))


def _build_render_groups(
    logical_panels: list[PanelRegion],
    orig_w: int,
    orig_h: int,
    max_aspect_ratio: float,
    issues: list[BoundaryIssue],
    source_sha256: str,
) -> list[RenderGroup]:
    """Preserve independent logical panels; merge ONLY extreme unusable strips (>6.0 or caller cap)."""
    if len(logical_panels) <= 1:
        p0 = logical_panels[0] if logical_panels else None
        bx = [0, 0, orig_w, orig_h]
        return [
            RenderGroup(
                group_index=1,
                region_id=p0.region_id if p0 else compute_region_id([0.0, 0.0, 1.0, 1.0], source_sha256),
                panel_indices=[p.panel_index for p in logical_panels] or [1],
                bbox=bx,
                norm_bbox=[0.0, 0.0, 1.0, 1.0],
                reason="full_page",
            )
        ]

    groups: list[dict[str, Any]] = [
        {
            "panel_indices": [p.panel_index],
            "bbox": list(p.bbox),
            "region_id": p.region_id,
            "reason": "independent",
        }
        for p in logical_panels
    ]

    # Only merge an extreme unusable strip (> max_aspect_ratio, default 6.0) with its closest-union neighbor.
    changed = True
    while changed and len(groups) > 1:
        changed = False
        bad_idx = next((i for i, g in enumerate(groups) if aspect_ratio(g["bbox"]) > max_aspect_ratio), None)
        if bad_idx is None:
            break
        bad = groups[bad_idx]
        best_j = None
        best_score = (9999.0, 999999999)
        for j, other in enumerate(groups):
            if j == bad_idx:
                continue
            ub = union_bbox(bad["bbox"], other["bbox"])
            uar = aspect_ratio(ub)
            uarea = (ub[2] - ub[0]) * (ub[3] - ub[1])
            score = (uar, uarea)
            if score < best_score:
                best_score = score
                best_j = j
        if best_j is None:
            break
        partner = groups[best_j]
        merged_bbox = union_bbox(bad["bbox"], partner["bbox"])
        issues.append(
            BoundaryIssue(
                axis="horizontal" if (bad["bbox"][2] - bad["bbox"][0]) > (bad["bbox"][3] - bad["bbox"][1]) else "vertical",
                position_px=bad["bbox"][1],
                reason="extreme_aspect",
                detail=f"merged panels {bad['panel_indices']} + {partner['panel_indices']}",
            )
        )
        m_norm = [
            round(merged_bbox[0] / orig_w, 4),
            round(merged_bbox[1] / orig_h, 4),
            round(merged_bbox[2] / orig_w, 4),
            round(merged_bbox[3] / orig_h, 4),
        ]
        merged = {
            "panel_indices": sorted(set(bad["panel_indices"] + partner["panel_indices"])),
            "bbox": merged_bbox,
            "region_id": compute_region_id(m_norm, source_sha256),
            "reason": "merged_extreme_aspect",
        }
        keep_idx = min(bad_idx, best_j)
        drop_idx = max(bad_idx, best_j)
        groups[keep_idx] = merged
        groups.pop(drop_idx)
        changed = True

    if len(groups) == 1:
        g0 = groups[0]
        return [
            RenderGroup(
                group_index=1,
                region_id=g0["region_id"] or compute_region_id([0.0, 0.0, 1.0, 1.0], source_sha256),
                panel_indices=g0["panel_indices"],
                bbox=[0, 0, orig_w, orig_h],
                norm_bbox=[0.0, 0.0, 1.0, 1.0],
                reason=g0["reason"] if g0["reason"] != "independent" else "full_page",
            )
        ]

    band_h = max(1, orig_h // 14)
    groups.sort(key=lambda g: (g["bbox"][1] // band_h, -g["bbox"][0]))
    out: list[RenderGroup] = []
    for idx, g in enumerate(groups, start=1):
        bx = g["bbox"]
        norm = [
            round(bx[0] / orig_w, 4),
            round(bx[1] / orig_h, 4),
            round(bx[2] / orig_w, 4),
            round(bx[3] / orig_h, 4),
        ]
        out.append(
            RenderGroup(
                group_index=idx,
                region_id=g["region_id"] or compute_region_id(norm, source_sha256),
                panel_indices=g["panel_indices"],
                bbox=bx,
                norm_bbox=norm,
                reason=g["reason"],
            )
        )
    return out


def detect_page_layout(
    image_path: Path,
    *,
    confirmed_overlays: list[OverlayRegion | dict[str, Any]] | None = None,
    max_aspect_ratio: float = 4.5,
) -> PageLayout:
    """Detect logical panels using clean gutters + frame-border topology + confirmed-only overlays."""
    src_sha = sha256_file(image_path) if image_path.exists() else ""
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size
        work_w = min(960, orig_w)
        scale = work_w / float(orig_w)
        work_h = max(1, round(orig_h * scale))
        gray = im.convert("L").resize((work_w, work_h), Image.Resampling.BILINEAR)
        orig_bytes = gray.tobytes()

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
    min_panel_w = max(28, round(work_w * 0.12))
    min_panel_h = max(28, round(work_h * 0.06))

    issues: list[BoundaryIssue] = []
    raw_boxes = _xy_cut_v3(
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
        (x1, y1, x2, y2, ev)
        for (x1, y1, x2, y2, ev) in raw_boxes
        if (x2 - x1) >= work_w * 0.12 and (y2 - y1) >= work_h * 0.06
    ]

    inv_x = orig_w / float(work_w)
    inv_y = orig_h / float(work_h)
    unsorted: list[PanelRegion] = []
    for wx1, wy1, wx2, wy2, ev in kept:
        ox1 = max(0, min(orig_w - 1, round(wx1 * inv_x)))
        oy1 = max(0, min(orig_h - 1, round(wy1 * inv_y)))
        ox2 = max(ox1 + 1, min(orig_w, round(wx2 * inv_x)))
        oy2 = max(oy1 + 1, min(orig_h, round(wy2 * inv_y)))
        norm = [
            round(ox1 / orig_w, 4),
            round(oy1 / orig_h, 4),
            round(ox2 / orig_w, 4),
            round(oy2 / orig_h, 4),
        ]
        area_frac = ((ox2 - ox1) * (oy2 - oy1)) / max(1.0, float(orig_w * orig_h))
        unsorted.append(
            PanelRegion(
                panel_index=0,
                region_id=compute_region_id(norm, src_sha),
                bbox=[ox1, oy1, ox2, oy2],
                norm_bbox=norm,
                is_inset=(area_frac < 0.08),
                split_evidence=ev,
            )
        )

    logical_panels = _sort_manga_order(unsorted, orig_h)
    for idx, p in enumerate(logical_panels, start=1):
        p.panel_index = idx

    render_groups = _build_render_groups(logical_panels, orig_w, orig_h, max_aspect_ratio, issues, src_sha)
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
    max_aspect_ratio: float = 4.5,
    confirmed_overlays: list[OverlayRegion | dict[str, Any]] | None = None,
) -> list[DetectedPanel]:
    """Backward-compatible wrapper returning safe RenderGroups from ``detect_page_layout``."""
    return detect_page_layout(
        image_path,
        confirmed_overlays=confirmed_overlays,
        max_aspect_ratio=max_aspect_ratio,
    ).as_detected_panels()
