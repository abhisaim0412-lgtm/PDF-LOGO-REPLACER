"""
services/image_extractor.py
============================
Implements `extract_pdf_images()`: walks every page of a PDF with
PyMuPDF, pulls out every embedded raster image (xref), decodes it to a
PIL image, and records *every* rectangle on the page where that image
is actually drawn (a single embedded image can be reused/stamped
multiple times - e.g. the same sponsor logo repeated on every page).

This is intentionally format-agnostic: it does not care whether the
image "looks like" a logo yet - that judgment belongs to
`logo_detector.py`. This module's job is purely: find images + their
exact placement geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import fitz  # PyMuPDF
from PIL import Image

from utils import bytes_to_pil, get_logger

logger = get_logger(__name__)


@dataclass
class ImagePlacement:
    """One physical placement (stamp) of an embedded image on a page."""

    page_number: int
    x: float
    y: float
    width: float
    height: float
    rotation: float = 0.0


@dataclass
class ImageCandidate:
    """
    An embedded raster image plus every place it is drawn in the
    document. `image` is decoded once and reused for all placements.
    """

    xref: int
    image: Image.Image                 # RGBA PIL image
    placements: List[ImagePlacement] = field(default_factory=list)
    ext: str = "png"

    @property
    def native_width(self) -> int:
        return self.image.width

    @property
    def native_height(self) -> int:
        return self.image.height


class ImageExtractor:
    """Extracts every embedded raster image (and its placements) from a PDF."""

    def __init__(self, doc: fitz.Document):
        self.doc = doc

    def extract_pdf_images(self) -> List[ImageCandidate]:
        """
        Scan every page, decode every unique embedded image once (by
        xref), and record every rectangle where it appears.

        Returns:
            List[ImageCandidate] - one entry per unique xref, each with
            a list of on-page placements (rects in PDF point space).
        """
        candidates: dict[int, ImageCandidate] = {}

        for page_index in range(self.doc.page_count):
            page = self.doc[page_index]
            image_infos = page.get_image_info(xrefs=True)

            for info in image_infos:
                xref = info.get("xref", 0)
                bbox = info.get("bbox")
                if not xref or not bbox:
                    continue

                if xref not in candidates:
                    pil_img = self._decode_image(xref)
                    if pil_img is None:
                        continue
                    candidates[xref] = ImageCandidate(xref=xref, image=pil_img)

                x0, y0, x1, y1 = bbox
                rotation = self._infer_rotation(info)
                candidates[xref].placements.append(
                    ImagePlacement(
                        page_number=page_index,
                        x=x0,
                        y=y0,
                        width=x1 - x0,
                        height=y1 - y0,
                        rotation=rotation,
                    )
                )

        result = list(candidates.values())
        logger.info(
            "Extracted %d unique embedded image(s) across %d page(s) "
            "(%d total placements)",
            len(result),
            self.doc.page_count,
            sum(len(c.placements) for c in result),
        )
        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _decode_image(self, xref: int) -> Optional[Image.Image]:
        """Decode an embedded image xref into an RGBA PIL image."""
        try:
            info = self.doc.extract_image(xref)
            data = info["image"]
            pil_img = bytes_to_pil(data)

            # Merge an explicit soft-mask (alpha channel stored
            # separately) if PyMuPDF flagged one via `smask`.
            smask_xref = info.get("smask")
            if smask_xref:
                try:
                    mask_info = self.doc.extract_image(smask_xref)
                    mask_img = bytes_to_pil(mask_info["image"]).convert("L")
                    if mask_img.size != pil_img.size:
                        mask_img = mask_img.resize(pil_img.size)
                    pil_img.putalpha(mask_img)
                except Exception:  # pragma: no cover - defensive
                    pass

            return pil_img
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to decode xref %s: %s", xref, exc)
            return None

    @staticmethod
    def _infer_rotation(info: dict) -> float:
        """
        PyMuPDF's get_image_info() exposes a 3x2 transform matrix; a
        pure rotation shows up as off-diagonal terms. We approximate the
        rotation angle from the transform when present.
        """
        transform = info.get("transform")
        if not transform:
            return 0.0
        try:
            a, b, c, d, _e, _f = transform
            import math
            angle = math.degrees(math.atan2(b, a))
            # Snap to nearest common rotation to avoid floating noise.
            for snap in (0, 90, 180, 270, -90, -180, -270):
                if abs(angle - snap) < 2.0:
                    return float(snap % 360)
            return round(angle, 2)
        except Exception:
            return 0.0
