"""
services/job_store.py
======================
The REST workflow is split across several endpoints
(/upload-pdf, /upload-logo, /detect, /replace, /download) that all need
to share state for a given user session. `JobStore` is a small
in-memory registry keyed by `job_id` that holds file paths and the
latest detection results between calls.

For a single-process deployment this in-memory store is sufficient and
keeps the reference implementation simple. Swapping in Redis or a
database later only requires changing this one module.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from api.models import LogoRegion


@dataclass
class Job:
    job_id: str
    pdf_path: Optional[str] = None
    pdf_filename: Optional[str] = None
    logo_path: Optional[str] = None
    output_path: Optional[str] = None
    regions: List[LogoRegion] = field(default_factory=list)
    total_pages: int = 0


class JobStore:
    """Thread-safe in-memory job registry."""

    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, job_id: str) -> Job:
        with self._lock:
            job = Job(job_id=job_id)
            self._jobs[job_id] = job
            return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def get_or_create(self, job_id: str) -> Job:
        with self._lock:
            if job_id not in self._jobs:
                self._jobs[job_id] = Job(job_id=job_id)
            return self._jobs[job_id]

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)


# Process-wide singleton used by the API layer.
job_store = JobStore()
