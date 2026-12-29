"""Panel cropping and source-frame-preserving page recomposition."""

from __future__ import annotations

import io
import os
from pathlib import Path

from PIL import Image, ImageDraw

from .geometry import DetectedPanel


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
    *,
    preserve_source_gutters: bool = True,
) -> Path:
    """Re-composite HQ-rendered panels preserving authentic source margins/gutters & crisp borders."""
    with Image.open(original_page_path) as orig:
        orig_rgb = orig.convert("RGB")
        page_w, page_h = orig_rgb.size

    if preserve_source_gutters:
        # Preserve original white/dark gutters and outer margins cleanly around rendered panels.
        canvas = orig_rgb.copy()
        draw = ImageDraw.Draw(canvas)
        for panel, _ in rendered_panels:
            x1, y1, x2, y2 = panel.bbox
            draw.rectangle([x1, y1, x2 - 1, y2 - 1], fill=(255, 255, 255))
    else:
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
