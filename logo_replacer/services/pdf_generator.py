"""
services/pdf_generator.py
==========================
Implements `save_pdf()` (thin wrapper kept here for API symmetry with
the workflow diagram) and `preview_pdf()`, which rasterizes pages to
PNG and optionally overlays bounding boxes for detected logo regions -
used by the bonus "highlight detected logo positions" feature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import fitz  # PyMuPDF
from PIL import Image, ImageDraw

from utils import get_logger, pil_to_bytes

logger = get_logger(__name__)

_PALETTE = [
    (255, 99, 71), (30, 144, 255), (60, 179, 113), (238, 130, 238),
    (255, 165, 0), (0, 206, 209), (218, 112, 214), (255, 215, 0),
]


class PDFGenerator:
    """Handles final PDF persistence and human-friendly previews."""

    def __init__(self, doc: fitz.Document):
        self.doc = doc

    def save_pdf(self, output_path: str | Path) -> str:
        """Write the current in-memory document to disk as a new PDF."""
        output_path = str(output_path)
        self.doc.save(output_path, garbage=4, deflate=True, clean=True)
        logger.info("Generated final PDF at %s", output_path)
        return output_path

    def preview_pdf(self, page_number: int, dpi: int = 150,
                     regions: Optional[Iterable[dict]] = None) -> bytes:
        """
        Render a single page to PNG bytes. If `regions` is provided
        (list of dicts with x, y, width, height, cluster_id, confidence),
        draw labeled bounding boxes over each detected logo so the user
        can visually verify detections before replacing.
        """
        page = self.doc[page_number]
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = Image.open(__import__("io").BytesIO(pix.tobytes("png"))).convert("RGB")

        if regions:
            draw = ImageDraw.Draw(img)
            for region in regions:
                color = _PALETTE[region.get("cluster_id", 0) % len(_PALETTE)]
                x0 = region["x"] * zoom
                y0 = region["y"] * zoom
                x1 = (region["x"] + region["width"]) * zoom
                y1 = (region["y"] + region["height"]) * zoom
                draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
                label = f"logo #{region.get('cluster_id', '?')} " \
                        f"({region.get('confidence', 0):.0%})"
                text_bg = [x0, max(0, y0 - 16), x0 + 8 * len(label), y0]
                draw.rectangle(text_bg, fill=color)
                draw.text((x0 + 2, max(0, y0 - 15)), label, fill=(255, 255, 255))

        return pil_to_bytes(img, fmt="PNG")

    def preview_all_pages(self, dpi: int = 100,
                           regions_by_page: Optional[dict[int, list]] = None) -> List[bytes]:
        """Convenience helper: render every page (with optional highlights)."""
        regions_by_page = regions_by_page or {}
        return [
            self.preview_pdf(i, dpi=dpi, regions=regions_by_page.get(i))
            for i in range(self.doc.page_count)
        ]
