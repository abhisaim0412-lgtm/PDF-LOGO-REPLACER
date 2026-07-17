"""
services/pdf_reader.py
=======================
Thin, well-tested wrapper around PyMuPDF (fitz) for opening a PDF and
exposing page-level primitives that the rest of the pipeline needs:
page count, page size/rotation, rasterized previews, and raw text (used
later for OCR-context fallback on scanned pages via pdfplumber).

Kept separate from ImageExtractor so that "reading" concerns (opening,
paging, previewing) stay decoupled from "extraction" concerns (pulling
raster/vector logo candidates out of a page).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF
import pdfplumber

from utils import get_logger

logger = get_logger(__name__)


@dataclass
class PageInfo:
    """Lightweight metadata about a single PDF page."""

    number: int  # 0-indexed
    width: float
    height: float
    rotation: int
    has_text: bool


class PDFReader:
    """
    Opens a PDF file and provides read-only access to its pages.

    Usage:
        reader = PDFReader("uploads/proposal.pdf")
        for page_info in reader.iter_pages():
            ...
        reader.close()

    Can also be used as a context manager.
    """

    def __init__(self, pdf_path: str | Path):
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        self.doc: fitz.Document = fitz.open(self.pdf_path)
        logger.info("Opened PDF '%s' with %d page(s)", self.pdf_path.name, self.page_count)

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------
    def __enter__(self) -> "PDFReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self.doc:
            self.doc.close()

    # ------------------------------------------------------------------
    # Page access
    # ------------------------------------------------------------------
    @property
    def page_count(self) -> int:
        return self.doc.page_count

    def get_page(self, page_number: int) -> fitz.Page:
        return self.doc[page_number]

    def iter_pages(self):
        """Yield PageInfo for every page in the document."""
        for i in range(self.page_count):
            page = self.doc[i]
            text = page.get_text("text").strip()
            yield PageInfo(
                number=i,
                width=page.rect.width,
                height=page.rect.height,
                rotation=page.rotation,
                has_text=bool(text),
            )

    def render_page_to_png(self, page_number: int, dpi: int = 150) -> bytes:
        """Rasterize a page to PNG bytes (used for preview / scanned-page OCR)."""
        page = self.doc[page_number]
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        return pix.tobytes("png")

    def get_text_blocks(self, page_number: int) -> List[dict]:
        """
        Return text blocks with bounding boxes for a page, used to detect
        sponsor-context keywords ("Sponsored by", "Powered by", etc.)
        near candidate logo images.
        """
        page = self.doc[page_number]
        blocks = page.get_text("dict").get("blocks", [])
        results = []
        for b in blocks:
            if b.get("type") != 0:  # 0 = text block
                continue
            text = "".join(
                span.get("text", "")
                for line in b.get("lines", [])
                for span in line.get("spans", [])
            ).strip()
            if text:
                results.append({"bbox": b["bbox"], "text": text})
        return results

    def is_scanned_page(self, page_number: int) -> bool:
        """
        Heuristic: a page with (almost) no extractable text but at least
        one large image is likely a scanned page, requiring OCR-based
        analysis rather than pure vector/raster extraction.
        """
        page = self.doc[page_number]
        text = page.get_text("text").strip()
        images = page.get_images(full=True)
        return len(text) < 20 and len(images) > 0

    def extract_with_pdfplumber(self) -> "pdfplumber.PDF":
        """Return a pdfplumber handle for advanced layout/table analysis."""
        return pdfplumber.open(self.pdf_path)
