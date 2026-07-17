"""
config.py
=========
Centralized, environment-overridable configuration for the AI PDF Logo
Replacer. Keeping every tunable threshold here means the detection /
matching heuristics can be tuned without touching business logic.
"""

from __future__ import annotations

import os
from pathlib import Path


class Settings:
    """Application-wide settings and heuristic thresholds."""

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    BASE_DIR: Path = Path(__file__).resolve().parent
    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    OUTPUT_DIR: Path = BASE_DIR / "output"
    STATIC_DIR: Path = BASE_DIR / "static"
    TEMPLATES_DIR: Path = BASE_DIR / "templates"

    # ------------------------------------------------------------------
    # Server
    # ------------------------------------------------------------------
    HOST: str = os.getenv("APP_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("APP_PORT", "8000"))
    DEBUG: bool = os.getenv("APP_DEBUG", "true").lower() == "true"

    # ------------------------------------------------------------------
    # Logo candidate heuristics (Step 5 / Smart Detection)
    # ------------------------------------------------------------------
    # Images smaller than this fraction of the page area are "small" and
    # more likely to be logos/icons than full-bleed photographs.
    MAX_LOGO_AREA_RATIO: float = 0.12          # 12% of page area
    MIN_LOGO_AREA_RATIO: float = 0.00015       # ignore 1x1 tracking pixels

    # Absolute pixel bounds (in the *rendered* embedded image) for a
    # plausible logo raster.
    MIN_LOGO_DIM_PX: int = 20
    MAX_LOGO_DIM_PX: int = 3000

    # Logos are rarely extremely elongated banners or perfect 1:1 photos.
    MIN_ASPECT_RATIO: float = 0.2   # width / height
    MAX_ASPECT_RATIO: float = 6.0

    # Photographs tend to have high color variance / entropy and low
    # transparency. These thresholds bias the classifier away from photos.
    MAX_COLOR_STD_FOR_LOGO: float = 68.0       # std-dev of pixel values
    MIN_TRANSPARENCY_BONUS_RATIO: float = 0.02  # >=2% transparent pixels

    # Repetition: a logo that appears >= this many times across the
    # document is almost certainly a sponsor mark, not incidental art.
    MIN_REPEAT_COUNT_FOR_HIGH_CONFIDENCE: int = 2

    # Perceptual-hash Hamming distance below which two images are
    # considered "the same logo" (0 = identical).
    PHASH_MATCH_THRESHOLD: int = 8
    PHASH_SIZE: int = 16

    # ORB / feature matching
    ORB_N_FEATURES: int = 500
    ORB_GOOD_MATCH_RATIO: float = 0.75
    ORB_MIN_GOOD_MATCHES: int = 12

    # Histogram similarity (correlation, 1.0 = identical)
    HIST_SIMILARITY_THRESHOLD: float = 0.85

    # Overall composite score (0-1) an image must reach to be classified
    # as a "logo candidate".
    LOGO_SCORE_THRESHOLD: float = 0.45

    # OCR
    OCR_ENABLED: bool = os.getenv("OCR_ENABLED", "true").lower() == "true"
    OCR_LANGUAGES: list[str] = ["en"]
    OCR_SEARCH_MARGIN_PX: int = 60  # look for text within this margin of an image

    # Sponsor-context keywords that raise confidence when found near an
    # image (proposal / brochure vocabulary). Not required, only a boost.
    SPONSOR_CONTEXT_KEYWORDS: list[str] = [
        "sponsor", "sponsored", "partner", "powered by", "in association",
        "presented by", "logo", "brand", "gold sponsor", "silver sponsor",
        "platinum", "title sponsor", "co-sponsor", "supported by",
    ]

    # ------------------------------------------------------------------
    # Rendering / output quality
    # ------------------------------------------------------------------
    RENDER_DPI: int = 200            # for preview rasterization
    PDF_ZOOM_FOR_ANALYSIS: float = 2.0

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    MAX_UPLOAD_MB: int = 50


settings = Settings()

# Ensure required runtime directories exist.
for _dir in (settings.UPLOAD_DIR, settings.OUTPUT_DIR,
             settings.STATIC_DIR, settings.TEMPLATES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
