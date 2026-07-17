"""
api/routes.py
==============
REST API surface for the AI PDF Logo Replacer.

Endpoints
---------
POST   /upload-pdf              Upload the source PDF, returns job_id
POST   /upload-logo              Upload the replacement PNG logo
POST   /detect                   Run smart logo detection on the PDF
GET    /preview/{job_id}/{page}  Rasterized page preview w/ highlights
POST   /manual-region             Add a manually-selected logo region
DELETE /region/{job_id}/{region_id}  Remove an incorrect detection
POST   /replace                  Replace detected logos, produce output PDF
GET    /download/{job_id}        Download the finished PDF
GET    /status/{job_id}          Inspect job progress
"""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import fitz
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image

from api.models import (
    DeleteRegionRequest, DetectionReport, JobStatus, LogoRegion,
    ManualRegionRequest, ReplaceReport, ReplaceRequest,
)
from config import settings
from services.image_extractor import ImageExtractor
from services.job_store import job_store
from services.logo_detector import LogoDetector
from services.logo_matcher import cluster_logo_candidates
from services.logo_replacer import LogoReplacer, ReplacementRegion
from services.pdf_generator import PDFGenerator
from services.pdf_reader import PDFReader
from utils import get_logger, new_id, pil_to_bytes

logger = get_logger(__name__)
router = APIRouter()


# ----------------------------------------------------------------------
# Step 1 & 2: Uploads
# ----------------------------------------------------------------------
@router.post("/upload-pdf", response_model=JobStatus, tags=["Upload"])
async def upload_pdf(file: UploadFile = File(...), job_id: str | None = Form(None)):
    """Upload the source sponsorship PDF and initialize a job."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "File must be a .pdf")

    job_id = job_id or new_id("job")
    job = job_store.get_or_create(job_id)

    dest = settings.UPLOAD_DIR / f"{job_id}_source.pdf"
    content = await file.read()
    if len(content) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF exceeds {settings.MAX_UPLOAD_MB}MB limit")
    dest.write_bytes(content)

    job.pdf_path = str(dest)
    job.pdf_filename = file.filename
    with fitz.open(dest) as doc:
        job.total_pages = doc.page_count

    logger.info("[%s] PDF uploaded: %s (%d pages)", job_id, file.filename, job.total_pages)
    return _job_status(job)


@router.post("/upload-logo", response_model=JobStatus, tags=["Upload"])
async def upload_logo(job_id: str = Form(...), file: UploadFile = File(...)):
    """Upload the replacement logo (PNG, ideally with transparency)."""
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job_id - call /upload-pdf first")

    content = await file.read()
    try:
        img = Image.open(io.BytesIO(content)).convert("RGBA")
    except Exception:
        raise HTTPException(400, "Uploaded logo is not a valid image")

    dest = settings.UPLOAD_DIR / f"{job_id}_logo.png"
    img.save(dest, format="PNG")
    job.logo_path = str(dest)

    logger.info("[%s] Logo uploaded: %s (%dx%d)", job_id, file.filename, img.width, img.height)
    return _job_status(job)


# ----------------------------------------------------------------------
# Steps 3-6: Detection
# ----------------------------------------------------------------------
@router.post("/detect", response_model=DetectionReport, tags=["Detection"])
async def detect_logos(job_id: str = Form(...)):
    """
    Analyze every page/embedded image in the uploaded PDF and identify
    likely sponsor-logo placements using generic visual heuristics
    (no hardcoded brand).
    """
    job = job_store.get(job_id)
    if job is None or not job.pdf_path:
        raise HTTPException(404, "Upload a PDF first via /upload-pdf")

    start = time.perf_counter()

    with PDFReader(job.pdf_path) as reader:
        extractor = ImageExtractor(reader.doc)
        candidates = extractor.extract_pdf_images()

        detector = LogoDetector(reader)
        scored = detector.detect_logo_regions(candidates)

        logo_scored = [s for s in scored if s.score >= settings.LOGO_SCORE_THRESHOLD
                        and not s.is_photo_like]

        # Cluster visually-identical logos so every occurrence -
        # even across differently-compressed embeds - is grouped and
        # replaced together.
        images = [s.candidate.image for s in logo_scored]
        cluster_ids = cluster_logo_candidates(images) if images else []

        regions: list[LogoRegion] = []
        for score, cluster_id in zip(logo_scored, cluster_ids):
            thumb = score.candidate.image.copy()
            thumb.thumbnail((96, 96))
            thumb_b64 = base64.b64encode(pil_to_bytes(thumb, "PNG")).decode("ascii")

            for placement in score.candidate.placements:
                regions.append(LogoRegion(
                    region_id=new_id("region"),
                    page_number=placement.page_number,
                    x=placement.x,
                    y=placement.y,
                    width=placement.width,
                    height=placement.height,
                    rotation=placement.rotation,
                    confidence=round(score.score, 3),
                    cluster_id=cluster_id,
                    source="raster",
                    xref=score.candidate.xref,
                    reasons=score.reasons,
                    thumbnail_b64=thumb_b64,
                    selected=True,
                ))

        total_images_scanned = len(candidates)
        total_pages = reader.page_count

    job.regions = regions
    job.total_pages = total_pages
    elapsed = time.perf_counter() - start

    logger.info("[%s] Detection complete: %d region(s) across %d cluster(s) in %.2fs",
                job_id, len(regions), len(set(cluster_ids)) if cluster_ids else 0, elapsed)

    return DetectionReport(
        job_id=job_id,
        pdf_filename=job.pdf_filename or "",
        total_pages=total_pages,
        total_images_scanned=total_images_scanned,
        total_logos_found=len(regions),
        clusters=len(set(cluster_ids)) if cluster_ids else 0,
        processing_time_seconds=round(elapsed, 3),
        regions=regions,
    )


# ----------------------------------------------------------------------
# Bonus: preview with highlighted detections
# ----------------------------------------------------------------------
@router.get("/preview/{job_id}/{page_number}", tags=["Preview"])
async def preview_page(job_id: str, page_number: int, highlight: bool = True):
    """Return a PNG preview of a page, optionally with detection boxes drawn."""
    job = job_store.get(job_id)
    if job is None or not job.pdf_path:
        raise HTTPException(404, "Unknown job or missing PDF")
    if page_number < 0 or page_number >= job.total_pages:
        raise HTTPException(400, "page_number out of range")

    with fitz.open(job.pdf_path) as doc:
        generator = PDFGenerator(doc)
        regions = None
        if highlight:
            regions = [
                {"x": r.x, "y": r.y, "width": r.width, "height": r.height,
                 "cluster_id": r.cluster_id, "confidence": r.confidence}
                for r in job.regions if r.page_number == page_number and r.selected
            ]
        png_bytes = generator.preview_pdf(page_number, dpi=settings.RENDER_DPI, regions=regions)

    return StreamingResponse(io.BytesIO(png_bytes), media_type="image/png")


# ----------------------------------------------------------------------
# Bonus: manual correction of detections
# ----------------------------------------------------------------------
@router.post("/manual-region", response_model=LogoRegion, tags=["Detection"])
async def add_manual_region(payload: ManualRegionRequest):
    """Allow the user to manually mark an additional logo position."""
    job = job_store.get(payload.job_id)
    if job is None:
        raise HTTPException(404, "Unknown job_id")

    existing_manual_ids = [r.cluster_id for r in job.regions if r.source == "manual"]
    cluster_id = min(existing_manual_ids, default=-1) - 1 if existing_manual_ids else -1

    region = LogoRegion(
        region_id=new_id("region"),
        page_number=payload.page_number,
        x=payload.x, y=payload.y,
        width=payload.width, height=payload.height,
        rotation=payload.rotation,
        confidence=1.0,
        cluster_id=cluster_id,
        source="manual",
        xref=None,
        reasons=["manually added by user"],
        thumbnail_b64=None,
        selected=True,
    )
    job.regions.append(region)
    return region


@router.delete("/region/{job_id}/{region_id}", tags=["Detection"])
async def delete_region(job_id: str, region_id: str):
    """Remove an incorrect detection so it is not replaced."""
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job_id")
    before = len(job.regions)
    job.regions = [r for r in job.regions if r.region_id != region_id]
    if len(job.regions) == before:
        raise HTTPException(404, "region_id not found")
    return {"status": "deleted", "region_id": region_id}


# ----------------------------------------------------------------------
# Steps 7-9: Replacement
# ----------------------------------------------------------------------
@router.post("/replace", response_model=ReplaceReport, tags=["Replace"])
async def replace_logos(payload: ReplaceRequest):
    """Replace every selected detected logo region with the uploaded logo."""
    job = job_store.get(payload.job_id)
    if job is None or not job.pdf_path:
        raise HTTPException(404, "Upload a PDF first via /upload-pdf")
    if not job.logo_path:
        raise HTTPException(400, "Upload a replacement logo first via /upload-logo")
    if not job.regions:
        raise HTTPException(400, "No detections available - call /detect first")

    start = time.perf_counter()

    target_ids = set(payload.region_ids) if payload.region_ids else None
    regions_to_replace = [
        r for r in job.regions
        if r.selected and (target_ids is None or r.region_id in target_ids)
    ]

    new_logo = Image.open(job.logo_path).convert("RGBA")

    with fitz.open(job.pdf_path) as doc:
        replacer = LogoReplacer(doc)
        replaced_count = 0
        for region in regions_to_replace:
            try:
                replacer.replace_logo(
                    ReplacementRegion(
                        page_number=region.page_number,
                        x=region.x, y=region.y,
                        width=region.width, height=region.height,
                        rotation=region.rotation,
                    ),
                    new_logo,
                )
                replaced_count += 1
            except Exception as exc:
                logger.warning("[%s] Failed to replace region %s: %s",
                                job.job_id, region.region_id, exc)

        output_filename = f"{job.job_id}_replaced.pdf"
        output_path = settings.OUTPUT_DIR / output_filename
        replacer.save_pdf(str(output_path))

    job.output_path = str(output_path)
    elapsed = time.perf_counter() - start

    logger.info("[%s] Replacement complete: %d/%d region(s) in %.2fs",
                job.job_id, replaced_count, len(regions_to_replace), elapsed)

    return ReplaceReport(
        job_id=job.job_id,
        total_logos_found=len(job.regions),
        total_logos_replaced=replaced_count,
        processing_time_seconds=round(elapsed, 3),
        output_filename=output_filename,
        download_url=f"/download/{job.job_id}",
    )


# ----------------------------------------------------------------------
# Step 10: Download
# ----------------------------------------------------------------------
@router.get("/download/{job_id}", tags=["Download"])
async def download_result(job_id: str):
    """Download the finished, edited PDF."""
    job = job_store.get(job_id)
    if job is None or not job.output_path or not Path(job.output_path).exists():
        raise HTTPException(404, "No processed output for this job yet - call /replace first")

    filename = f"{Path(job.pdf_filename or 'document').stem}_rebranded.pdf"
    return FileResponse(job.output_path, media_type="application/pdf", filename=filename)


# ----------------------------------------------------------------------
# Status
# ----------------------------------------------------------------------
@router.get("/status/{job_id}", response_model=JobStatus, tags=["Status"])
async def job_status(job_id: str):
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job_id")
    return _job_status(job)


def _job_status(job) -> JobStatus:
    return JobStatus(
        job_id=job.job_id,
        has_pdf=bool(job.pdf_path),
        has_logo=bool(job.logo_path),
        has_detection=bool(job.regions),
        has_output=bool(job.output_path),
    )
