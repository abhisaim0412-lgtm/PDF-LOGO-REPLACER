"""
services/logo_replacer.py
==========================
Implements `replace_logo()`: given a target region (page, x, y, width,
height, rotation) and the user's uploaded replacement logo, this module

  1. Redacts (removes) only the original logo's exact bounding box,
     leaving all surrounding text/vector-graphics untouched.
  2. Resizes the uploaded PNG to fit within the original bounding box
     using a "contain" fit - preserving the logo's own aspect ratio,
     matching the original footprint's width/height as closely as
     possible, and centering it so margins stay visually balanced.
  3. Re-inserts the resized logo (with alpha transparency preserved)
     at the exact original position and rotation.

Because step (1) only touches the specific rectangle of the detected
image, all other page content (headings, paragraphs, tables, other
images, vector art) is left byte-for-byte untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import fitz  # PyMuPDF
from PIL import Image

from utils import get_logger, pil_to_bytes

logger = get_logger(__name__)


@dataclass
class ReplacementRegion:
    """Geometry describing where + how to place the replacement logo."""

    page_number: int
    x: float
    y: float
    width: float
    height: float
    rotation: float = 0.0


class LogoReplacer:
    """Performs logo replacement operations on an open PyMuPDF document."""

    def __init__(self, doc: fitz.Document):
        self.doc = doc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def replace_logo(self, region: ReplacementRegion, new_logo: Image.Image) -> None:
        """
        Replace whatever is drawn inside `region` with `new_logo`,
        preserving aspect ratio, transparency, and exact placement.
        """
        page = self.doc[region.page_number]
        rect = fitz.Rect(region.x, region.y, region.x + region.width,
                          region.y + region.height)

        self._redact_region(page, rect)
        fitted_rect, prepared_logo = self._fit_logo(rect, new_logo)
        self._insert_logo(page, fitted_rect, prepared_logo, region.rotation)

        logger.info(
            "Replaced logo on page %d at (%.1f, %.1f, %.1f, %.1f)",
            region.page_number, rect.x0, rect.y0, rect.x1, rect.y1,
        )

    def save_pdf(self, output_path: str) -> str:
        """Persist the (possibly modified) document to `output_path`."""
        self.doc.save(output_path, garbage=4, deflate=True, clean=True)
        logger.info("Saved output PDF to %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _redact_region(page: fitz.Page, rect: fitz.Rect) -> None:
        """
        Remove exactly the pixels/vectors inside `rect` (the original
        logo's bounding box) without touching anything outside it, then
        immediately apply the redaction so the underlying image content
        is actually deleted from the page's content stream.

        IMPORTANT: we use PDF_REDACT_IMAGE_PIXELS here, not
        PDF_REDACT_IMAGE_REMOVE. `images=PDF_REDACT_IMAGE_REMOVE` deletes
        the *entire* image object as soon as it merely overlaps the
        redaction rectangle - and sponsor logos are almost always placed
        on top of (or right next to) a larger background photo/graphic,
        so that larger image's bounding box overlaps our small logo
        rect too. The old code was therefore wiping out every photo,
        icon, and background graphic on the page that happened to sit
        under/near the logo, leaving only the newly-inserted logo
        behind. PDF_REDACT_IMAGE_PIXELS instead blanks out only the
        pixels that actually fall inside the redaction rectangle,
        leaving the rest of any larger overlapping image completely
        intact.
        """
        # Small outward epsilon avoids stray anti-aliased slivers of the
        # old logo surviving at the very edge of the box.
        pad = 0.5
        padded = fitz.Rect(rect.x0 - pad, rect.y0 - pad, rect.x1 + pad, rect.y1 + pad)
        page.add_redact_annot(padded, fill=None)
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)

    @staticmethod
    def _fit_logo(rect: fitz.Rect, logo: Image.Image) -> tuple[fitz.Rect, Image.Image]:
        """
        Compute a "contain" fit: scale `logo` to fit entirely within
        `rect` while preserving its own aspect ratio, then center it,
        which keeps symmetric margins matching the original footprint.
        """
        box_w, box_h = rect.width, rect.height
        logo_w, logo_h = logo.size
        if logo_w == 0 or logo_h == 0:
            return rect, logo

        scale = min(box_w / logo_w, box_h / logo_h)
        new_w, new_h = logo_w * scale, logo_h * scale

        offset_x = (box_w - new_w) / 2.0
        offset_y = (box_h - new_h) / 2.0
        fitted_rect = fitz.Rect(
            rect.x0 + offset_x,
            rect.y0 + offset_y,
            rect.x0 + offset_x + new_w,
            rect.y0 + offset_y + new_h,
        )

        # Upscale the raster itself at reasonably high resolution so the
        # embedded PDF image doesn't look blurry versus the original.
        target_px_w = max(int(new_w * 4), 1)
        target_px_h = max(int(new_h * 4), 1)
        resized = logo.convert("RGBA").resize((target_px_w, target_px_h), Image.LANCZOS)
        return fitted_rect, resized

    @staticmethod
    def _insert_logo(page: fitz.Page, rect: fitz.Rect, logo: Image.Image,
                      rotation: float) -> None:
        """Insert the prepared (already-fitted, RGBA) logo into the page."""
        png_bytes = pil_to_bytes(logo, fmt="PNG")
        rotate = LogoReplacer._snap_rotation(rotation)
        page.insert_image(rect, stream=png_bytes, keep_proportion=True, rotate=rotate)

    @staticmethod
    def _snap_rotation(rotation: float) -> int:
        """PyMuPDF's insert_image only accepts 0/90/180/270 rotate values."""
        allowed = (0, 90, 180, 270)
        return min(allowed, key=lambda a: abs(((rotation - a) + 180) % 360 - 180))
