"""
utils.py
========
Small, dependency-light helper functions shared across the services
layer: id generation, image conversion helpers, logging setup, and
geometry helpers.
"""

from __future__ import annotations

import io
import logging
import time
import uuid
from typing import Tuple

import numpy as np
from PIL import Image


def get_logger(name: str) -> logging.Logger:
    """Return a configured module-level logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def new_id(prefix: str = "job") -> str:
    """Generate a short, collision-resistant identifier."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Timer:
    """Context manager that records elapsed wall-clock time in seconds."""

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._start


def pil_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """Serialize a PIL image to raw bytes."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def bytes_to_pil(data: bytes) -> Image.Image:
    """Load raw image bytes into a PIL image (RGBA for safety)."""
    return Image.open(io.BytesIO(data)).convert("RGBA")


def pil_to_cv2(image: Image.Image) -> np.ndarray:
    """Convert a PIL RGBA/RGB image to an OpenCV BGR(A) numpy array."""
    arr = np.array(image)
    if arr.ndim == 2:  # grayscale
        return arr
    if arr.shape[2] == 4:
        return arr[:, :, [2, 1, 0, 3]]  # RGBA -> BGRA
    return arr[:, :, ::-1]  # RGB -> BGR


def cv2_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR(A) numpy array back to a PIL image."""
    if arr.ndim == 2:
        return Image.fromarray(arr)
    if arr.shape[2] == 4:
        rgba = arr[:, :, [2, 1, 0, 3]]
        return Image.fromarray(rgba, mode="RGBA")
    rgb = arr[:, :, ::-1]
    return Image.fromarray(rgb, mode="RGB")


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def rects_overlap(a: Tuple[float, float, float, float],
                   b: Tuple[float, float, float, float]) -> bool:
    """Return True if two (x0, y0, x1, y1) rectangles overlap."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def iou(a: Tuple[float, float, float, float],
        b: Tuple[float, float, float, float]) -> float:
    """Intersection-over-union of two (x0, y0, x1, y1) rectangles."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    inter_x0, inter_y0 = max(ax0, bx0), max(ay0, by0)
    inter_x1, inter_y1 = min(ax1, bx1), min(ay1, by1)
    if inter_x1 <= inter_x0 or inter_y1 <= inter_y0:
        return 0.0
    inter_area = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0
