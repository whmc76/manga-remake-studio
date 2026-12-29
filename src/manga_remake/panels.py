"""Backward-compatible façade exporting the v3 frame-topology layout package."""

from __future__ import annotations

from .layout import (
    DETECTOR_VERSION,
    BoundaryIssue,
    DetectedPanel,
    OverlayRegion,
    PageLayout,
    PanelRegion,
    RenderGroup,
    composite_panels_to_page,
    crop_panel,
    detect_manga_panels,
    detect_page_layout,
)

__all__ = [
    "DETECTOR_VERSION",
    "BoundaryIssue",
    "DetectedPanel",
    "OverlayRegion",
    "PageLayout",
    "PanelRegion",
    "RenderGroup",
    "composite_panels_to_page",
    "crop_panel",
    "detect_manga_panels",
    "detect_page_layout",
]
