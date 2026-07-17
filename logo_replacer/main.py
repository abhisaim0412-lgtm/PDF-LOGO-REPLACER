"""
main.py
=======
FastAPI application entry point for the AI PDF Logo Replacer.

Run with:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Interactive API docs are then available at /docs (Swagger) and /redoc.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routes import router as api_router
from config import settings

app = FastAPI(
    title="AI PDF Logo Replacer",
    description=(
        "Automatically detects sponsor logos anywhere in a PDF using "
        "generic visual heuristics (no hardcoded brand) and replaces "
        "every occurrence with an uploaded replacement logo, while "
        "preserving layout, text, vector graphics, and PDF quality."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(settings.STATIC_DIR)), name="static")
app.include_router(api_router)


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "AI PDF Logo Replacer",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
