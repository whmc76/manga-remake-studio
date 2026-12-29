"""Layout geometry data contracts with stable geometry-anchored region IDs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DetectedPanel(BaseModel):
    """Exact pixel and normalized bounding box of one story panel or render group."""

    panel_index: int
    region_id: str = ""
    bbox: list[int]  # [x1, y1, x2, y2] in original image pixel coords
    norm_bbox: list[float]  # [x1, y1, x2, y2] in [0.0, 1.0]


class PanelRegion(BaseModel):
    panel_index: int
    region_id: str = ""
    bbox: list[int]
    norm_bbox: list[float]
    is_inset: bool = False
    split_evidence: str = "clean_gutter"
    padding_px: int = 0


class OverlayRegion(BaseModel):
    region_id: str
    bbox: list[float]  # normalized [x1, y1, x2, y2]
    confirmed: bool = False


class RenderGroup(BaseModel):
    group_index: int
    region_id: str = ""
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
    detector_version: str = "v3_frame_topology"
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
                region_id=g.region_id,
                bbox=list(g.bbox),
                norm_bbox=list(g.norm_bbox),
            )
            for g in self.render_groups
        ]


def aspect_ratio(bbox: list[int]) -> float:
    w = max(1.0, float(bbox[2] - bbox[0]))
    h = max(1.0, float(bbox[3] - bbox[1]))
    return max(w / h, h / w)


def union_bbox(a: list[int], b: list[int]) -> list[int]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
