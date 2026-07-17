"""
services/logo_detector.py
==========================
Implements `detect_logo_regions()`: given the raw list of embedded
images (from ImageExtractor) plus page/text context (from PDFReader),
compute a composite "logo likelihood" score for each image using a
battery of cheap, explainable heuristics - NOT a hardcoded brand match:

  - Aspect ratio (logos are rarely extreme banners or 1:1 photo-like)
  - Small image size relative to the page (logos are compact marks)
  - Transparent background (very strong logo signal - PNG w/ alpha)
  - Low color variance / low-entropy flat regions (vs. busy photographs)
  - Repetition across the document (same xref/hash stamped >= 2x)
  - Nearby OCR/text context ("Sponsored by", "Powered by", "Partners")
  - Connected-component / edge density (logos = few solid shapes,
    photos = dense high-frequency detail)

Each heuristic contributes a weighted vote; the final score is clamped
to [0, 1]. Only images crossing `LOGO_SCORE_THRESHOLD` are surfaced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from config import settings
from services.image_extractor import ImageCandidate
from services.pdf_reader import PDFReader
from utils import get_logger, pil_to_cv2

logger = get_logger(__name__)

try:
    import easyocr
    _EASYOCR_AVAILABLE = True
except Exception:  # pragma: no cover - optional heavy dependency
    _EASYOCR_AVAILABLE = False


@dataclass
class LogoScore:
    """Detection outcome for a single embedded image."""

    candidate: ImageCandidate
    score: float
    reasons: List[str] = field(default_factory=list)
    is_photo_like: bool = False


class LogoDetector:
    """
    Scores ImageCandidate objects to identify which are likely sponsor
    logos, using only generic visual/contextual heuristics so the
    pipeline generalizes to *any* sponsorship PDF, not just one brand.
    """

    _ocr_reader = None  # lazy singleton, shared across instances

    def __init__(self, reader: PDFReader):
        self.reader = reader
        self._page_areas = {
            info.number: info.width * info.height for info in reader.iter_pages()
        }
        self._page_text_blocks: dict[int, list] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect_logo_regions(self, candidates: List[ImageCandidate]) -> List[LogoScore]:
        """
        Score every candidate image and return them sorted by descending
        confidence. Candidates below the configured threshold are still
        returned (for transparency/debugging) but flagged accordingly
        via `.score`.
        """
        # Repetition counts help several heuristics below.
        repeat_counts = {c.xref: len(c.placements) for c in candidates}
        max_repeat = max(repeat_counts.values(), default=1)

        scored: List[LogoScore] = []
        for candidate in candidates:
            score, reasons, is_photo = self._score_candidate(
                candidate, repeat_counts[candidate.xref], max_repeat
            )
            scored.append(LogoScore(candidate=candidate, score=score,
                                     reasons=reasons, is_photo_like=is_photo))

        scored.sort(key=lambda s: s.score, reverse=True)
        n_logos = sum(1 for s in scored if s.score >= settings.LOGO_SCORE_THRESHOLD)
        logger.info("Scored %d image(s); %d classified as logo candidates",
                    len(scored), n_logos)
        return scored

    # ------------------------------------------------------------------
    # Scoring internals
    # ------------------------------------------------------------------
    def _score_candidate(self, candidate: ImageCandidate, repeat_count: int,
                          max_repeat: int) -> tuple[float, List[str], bool]:
        reasons: List[str] = []
        votes: List[float] = []
        img = candidate.image
        cv_img = pil_to_cv2(img)

        # 1) Aspect ratio -------------------------------------------------
        aspect = img.width / max(img.height, 1)
        if settings.MIN_ASPECT_RATIO <= aspect <= settings.MAX_ASPECT_RATIO:
            votes.append(0.15)
            reasons.append(f"plausible aspect ratio ({aspect:.2f})")
        else:
            votes.append(0.0)

        # 2) Relative size vs. page ---------------------------------------
        placement = candidate.placements[0]
        page_area = self._page_areas.get(placement.page_number, 1.0) or 1.0
        area_ratio = (placement.width * placement.height) / page_area
        if settings.MIN_LOGO_AREA_RATIO <= area_ratio <= settings.MAX_LOGO_AREA_RATIO:
            votes.append(0.2)
            reasons.append(f"compact size ({area_ratio * 100:.2f}% of page)")
        elif area_ratio > settings.MAX_LOGO_AREA_RATIO:
            votes.append(-0.25)  # likely a hero/background photo
        else:
            votes.append(-0.05)  # near-invisible artifact

        # 3) Transparency ---------------------------------------------------
        transparency_ratio = self._transparency_ratio(img)
        if transparency_ratio >= settings.MIN_TRANSPARENCY_BONUS_RATIO:
            votes.append(0.25)
            reasons.append(f"transparent background ({transparency_ratio * 100:.1f}% alpha)")

        # 4) Color variance (photo vs. flat-color mark) ---------------------
        # Only consider *opaque* pixels - fully transparent RGBA pixels are
        # often stored as (0,0,0,0) and would otherwise inject spurious
        # black-vs-color variance that has nothing to do with photo detail.
        color_std = self._opaque_color_std(img, cv_img)
        is_photo_like = color_std > settings.MAX_COLOR_STD_FOR_LOGO and transparency_ratio < 0.02
        if color_std <= settings.MAX_COLOR_STD_FOR_LOGO:
            votes.append(0.15)
            reasons.append(f"low color variance ({color_std:.1f}) typical of flat logo art")
        else:
            votes.append(-0.2)
            reasons.append(f"high color variance ({color_std:.1f}) suggests photograph")

        # 5) Repetition across the document ---------------------------------
        if repeat_count >= settings.MIN_REPEAT_COUNT_FOR_HIGH_CONFIDENCE:
            bonus = min(0.25, 0.08 * repeat_count)
            votes.append(bonus)
            reasons.append(f"repeated {repeat_count}x across the document")

        # 6) Edge / connected-component density ------------------------------
        shape_score = self._shape_density_score(cv_img)
        votes.append(shape_score["vote"])
        if shape_score["reason"]:
            reasons.append(shape_score["reason"])

        # 7) OCR nearby text context ------------------------------------------
        if settings.OCR_ENABLED:
            context_bonus, context_reason = self._nearby_text_context(placement)
            if context_bonus:
                votes.append(context_bonus)
                reasons.append(context_reason)

        raw_score = sum(votes)
        score = float(np.clip(raw_score, 0.0, 1.0))
        return score, reasons, is_photo_like

    @staticmethod
    def _opaque_color_std(img, cv_img: np.ndarray) -> float:
        """Color std-dev computed only over non-transparent pixels."""
        if cv_img.ndim != 3:
            return float(np.std(cv_img))
        rgb = cv_img[..., :3]
        if img.mode == "RGBA":
            alpha = np.array(img.split()[-1])
            mask = alpha >= 250
            if np.count_nonzero(mask) < 16:  # too few opaque pixels to judge
                return 0.0
            return float(np.std(rgb[mask]))
        return float(np.std(rgb))

    @staticmethod
    def _transparency_ratio(img) -> float:
        if img.mode != "RGBA":
            return 0.0
        alpha = np.array(img.split()[-1])
        transparent_px = np.sum(alpha < 250)
        return float(transparent_px) / alpha.size

    @staticmethod
    def _shape_density_score(cv_img: np.ndarray) -> dict:
        """
        Logos tend to be a handful of solid connected shapes; photos have
        dense, noisy edges everywhere. We use Canny edge density + the
        connected-component count as a proxy.
        """
        try:
            gray = cv2.cvtColor(cv_img[:, :, :3] if cv_img.ndim == 3 else cv_img,
                                 cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = float(np.count_nonzero(edges)) / edges.size

            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            n_components, _ = cv2.connectedComponents(binary)

            if edge_density < 0.08 and n_components < 60:
                return {"vote": 0.1, "reason": f"low edge density ({edge_density:.3f}), "
                                                f"{n_components} shapes - logo-like"}
            if edge_density > 0.25:
                return {"vote": -0.15, "reason": f"high edge density ({edge_density:.3f}) - photo-like"}
            return {"vote": 0.0, "reason": ""}
        except Exception:  # pragma: no cover - defensive
            return {"vote": 0.0, "reason": ""}

    def _nearby_text_context(self, placement) -> tuple[float, Optional[str]]:
        """
        Look for sponsor-context keywords (e.g. "Sponsored by", "Partners")
        in text blocks near the image's bounding box on its page.
        """
        blocks = self._page_text_blocks.get(placement.page_number)
        if blocks is None:
            blocks = self.reader.get_text_blocks(placement.page_number)
            self._page_text_blocks[placement.page_number] = blocks

        margin = settings.OCR_SEARCH_MARGIN_PX
        img_box = (placement.x - margin, placement.y - margin,
                   placement.x + placement.width + margin,
                   placement.y + placement.height + margin)

        for block in blocks:
            bx0, by0, bx1, by1 = block["bbox"]
            if bx1 < img_box[0] or bx0 > img_box[2] or by1 < img_box[1] or by0 > img_box[3]:
                continue
            text_lower = block["text"].lower()
            for kw in settings.SPONSOR_CONTEXT_KEYWORDS:
                if kw in text_lower:
                    return 0.15, f"nearby text mentions '{kw}'"
        return 0.0, None

    # ------------------------------------------------------------------
    # OCR (EasyOCR) - used for scanned pages / raster-only PDFs
    # ------------------------------------------------------------------
    @classmethod
    def _get_ocr_reader(cls):
        if not _EASYOCR_AVAILABLE:
            return None
        if cls._ocr_reader is None:
            try:
                cls._ocr_reader = easyocr.Reader(settings.OCR_LANGUAGES, gpu=False)
            except Exception as exc:  # pragma: no cover
                logger.warning("EasyOCR unavailable at runtime: %s", exc)
                cls._ocr_reader = None
        return cls._ocr_reader

    def ocr_text_near_image(self, page_png_bytes: bytes) -> List[str]:
        """Run OCR over a rasterized page (used for scanned PDFs)."""
        reader = self._get_ocr_reader()
        if reader is None:
            return []
        nparr = np.frombuffer(page_png_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        try:
            results = reader.readtext(img, detail=0)
            return results
        except Exception as exc:  # pragma: no cover
            logger.warning("OCR failed: %s", exc)
            return []
