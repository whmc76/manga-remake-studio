"""Pure Python + Pillow frame-topology manga panel detection and recomposition."""

from .composite import composite_panels_to_page, crop_panel
from .detector import DETECTOR_VERSION, detect_manga_panels, detect_page_layout
from .geometry import (
    BoundaryIssue,
    DetectedPanel,
    OverlayRegion,
    PageLayout,
    PanelRegion,
    RenderGroup,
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
