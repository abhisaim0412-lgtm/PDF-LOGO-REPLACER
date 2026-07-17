"""
services/logo_matcher.py
=========================
Implements `compare_images()` and clustering logic. Two images are
considered "the same logo" if they agree across multiple independent
signals:

  - Perceptual hash (pHash via DCT) Hamming distance
  - ORB feature matching (good match count)
  - Color histogram correlation

Clustering then groups every LogoScore candidate into buckets of
"visually identical" logos using a union-find over pairwise
`compare_images()` results. This is what lets the pipeline satisfy the
requirement: "If two images are almost identical, replace every
occurrence" - even if the sponsor logo was embedded as several
different xrefs (e.g. re-compressed per page) rather than one reused
image object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from PIL import Image

from config import settings
from utils import get_logger, pil_to_cv2

logger = get_logger(__name__)

_orb = cv2.ORB_create(nfeatures=settings.ORB_N_FEATURES)
_bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


@dataclass
class SimilarityResult:
    phash_distance: int
    orb_good_matches: int
    hist_similarity: float
    is_match: bool


def _phash(image: Image.Image, hash_size: int = None) -> np.ndarray:
    """
    Compute a perceptual hash (DCT-based, akin to pHash) without any
    extra dependency beyond PIL/NumPy/OpenCV.
    """
    hash_size = hash_size or settings.PHASH_SIZE
    img = image.convert("L").resize((hash_size * 4, hash_size * 4), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32)
    dct = cv2.dct(arr)
    dct_low = dct[:hash_size, :hash_size]
    med = np.median(dct_low)
    return (dct_low > med).flatten()


def _hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def _histogram_similarity(imgA: Image.Image, imgB: Image.Image) -> float:
    cvA = pil_to_cv2(imgA.convert("RGB"))
    cvB = pil_to_cv2(imgB.convert("RGB"))
    histA = cv2.calcHist([cvA], [0, 1, 2], None, [16, 16, 16], [0, 256, 0, 256, 0, 256])
    histB = cv2.calcHist([cvB], [0, 1, 2], None, [16, 16, 16], [0, 256, 0, 256, 0, 256])
    cv2.normalize(histA, histA)
    cv2.normalize(histB, histB)
    return float(cv2.compareHist(histA, histB, cv2.HISTCMP_CORREL))


def _orb_good_matches(imgA: Image.Image, imgB: Image.Image) -> int:
    grayA = cv2.cvtColor(pil_to_cv2(imgA.convert("RGB")), cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(pil_to_cv2(imgB.convert("RGB")), cv2.COLOR_BGR2GRAY)
    kpA, desA = _orb.detectAndCompute(grayA, None)
    kpB, desB = _orb.detectAndCompute(grayB, None)
    if desA is None or desB is None or len(kpA) < 2 or len(kpB) < 2:
        return 0
    matches = _bf_matcher.knnMatch(desA, desB, k=2)
    good = 0
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < settings.ORB_GOOD_MATCH_RATIO * n.distance:
            good += 1
    return good


def compare_images(imgA: Image.Image, imgB: Image.Image) -> SimilarityResult:
    """
    Compare two images with multiple complementary techniques and
    decide whether they depict the same logo (possibly at a different
    scale, compression level, or minor color-profile shift).
    """
    # Fast path: identical dimensions & near-identical pixels.
    hashA, hashB = _phash(imgA), _phash(imgB)
    phash_dist = _hamming(hashA, hashB)

    hist_sim = _histogram_similarity(imgA, imgB)

    orb_matches = 0
    # ORB is the most expensive step - skip if phash/hist already disagree
    # strongly, to keep clustering fast on documents with many images.
    if phash_dist <= settings.PHASH_MATCH_THRESHOLD * 2 or hist_sim >= 0.6:
        orb_matches = _orb_good_matches(imgA, imgB)

    is_match = (
        phash_dist <= settings.PHASH_MATCH_THRESHOLD
        or hist_sim >= settings.HIST_SIMILARITY_THRESHOLD
        or orb_matches >= settings.ORB_MIN_GOOD_MATCHES
    )

    return SimilarityResult(
        phash_distance=phash_dist,
        orb_good_matches=orb_matches,
        hist_similarity=hist_sim,
        is_match=is_match,
    )


class UnionFind:
    """Minimal union-find (disjoint set) for clustering candidates."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def cluster_logo_candidates(images: List[Image.Image]) -> List[int]:
    """
    Cluster a list of images into groups of visually identical logos.

    Returns:
        A list the same length as `images`, where `result[i]` is the
        cluster id assigned to `images[i]`.
    """
    n = len(images)
    uf = UnionFind(n)
    hashes = [_phash(img) for img in images]

    for i in range(n):
        for j in range(i + 1, n):
            # Cheap pre-filter using pHash before running the fuller
            # comparison (which includes ORB / histogram).
            if _hamming(hashes[i], hashes[j]) <= settings.PHASH_MATCH_THRESHOLD * 3:
                result = compare_images(images[i], images[j])
                if result.is_match:
                    uf.union(i, j)

    # Normalize cluster ids to a compact 0..k-1 range.
    roots = [uf.find(i) for i in range(n)]
    unique_roots = sorted(set(roots))
    root_to_id = {r: idx for idx, r in enumerate(unique_roots)}
    return [root_to_id[r] for r in roots]
