"""
api/models.py
=============
Pydantic schemas exchanged between the FastAPI backend and clients
(Streamlit frontend, cURL, or any other consumer).
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class LogoRegion(BaseModel):
    """A single detected logo occurrence inside the PDF."""

    region_id: str
    page_number: int = Field(..., description="0-indexed page number")
    x: float = Field(..., description="X position (PDF points, top-left origin)")
    y: float = Field(..., description="Y position (PDF points, top-left origin)")
    width: float
    height: float
    rotation: float = Field(0.0, description="Rotation in degrees, 0/90/180/270 typical")
    confidence: float = Field(..., ge=0.0, le=1.0)
    cluster_id: int = Field(..., description="Groups visually-identical logos together")
    source: str = Field("raster", description="raster | vector-heuristic")
    xref: Optional[int] = Field(None, description="PDF internal image xref, if raster")
    reasons: List[str] = Field(default_factory=list, description="Why this was flagged")
    thumbnail_b64: Optional[str] = Field(None, description="Small base64 PNG preview")
    selected: bool = Field(True, description="Whether to replace this occurrence")


class DetectionReport(BaseModel):
    job_id: str
    pdf_filename: str
    total_pages: int
    total_images_scanned: int
    total_logos_found: int
    clusters: int
    processing_time_seconds: float
    regions: List[LogoRegion]


class ManualRegionRequest(BaseModel):
    job_id: str
    page_number: int
    x: float
    y: float
    width: float
    height: float
    rotation: float = 0.0


class DeleteRegionRequest(BaseModel):
    job_id: str
    region_id: str


class ReplaceRequest(BaseModel):
    job_id: str
    region_ids: Optional[List[str]] = Field(
        None, description="Specific region ids to replace; None = replace all selected"
    )


class ReplaceReport(BaseModel):
    job_id: str
    total_logos_found: int
    total_logos_replaced: int
    processing_time_seconds: float
    output_filename: str
    download_url: str


class JobStatus(BaseModel):
    job_id: str
    has_pdf: bool
    has_logo: bool
    has_detection: bool
    has_output: bool
