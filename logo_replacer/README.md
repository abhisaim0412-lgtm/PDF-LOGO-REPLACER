# AI PDF Logo Replacer

Automatically finds every sponsor-logo placement in a PDF (sponsorship
proposals, brochures, pitch decks) using generic visual heuristics —
**no brand is hardcoded** — and replaces every occurrence with an
uploaded logo, while preserving text, vector graphics, layout, and
PDF quality.

## How detection works (no hardcoding)

`services/logo_detector.py` scores every embedded image using a
weighted combination of signals:

| Signal | What it measures |
|---|---|
| Aspect ratio | Logos are rarely extreme banners or 1:1 photos |
| Relative size | Logos are small/compact vs. the page |
| Transparency | PNG alpha channel is a strong logo signal |
| Color variance | Flat brand colors vs. noisy photographs |
| Repetition | Same/near-identical image stamped 2+ times |
| Edge/shape density | Few solid shapes (logo) vs. dense detail (photo) |
| Nearby OCR/text context | "Sponsored by", "Powered by", "Partners", etc. |

`services/logo_matcher.py` then clusters all logo-candidates that are
**visually identical** (perceptual hash + ORB feature matching +
histogram correlation), so if the same sponsor mark was embedded
multiple times (even re-compressed differently per page), every
occurrence is grouped and replaced together.

## Replacement (pixel-perfect placement)

`services/logo_replacer.py`:
1. Redacts only the exact bounding box of the original logo (nothing
   else on the page is touched).
2. Resizes the uploaded logo with a "contain" fit — preserves its own
   aspect ratio, fits within the original footprint, and centers it so
   margins stay visually balanced.
3. Re-inserts the logo at the exact original position/rotation with
   alpha transparency preserved.

## Project structure

```
logo_replacer/
├── app.py                  # Optional Streamlit frontend
├── main.py                 # FastAPI entry point
├── config.py                # Tunable thresholds
├── utils.py                 # Shared helpers
├── requirements.txt
├── services/
│   ├── pdf_reader.py         # Open PDF, page metadata, text blocks
│   ├── image_extractor.py    # extract_pdf_images()
│   ├── logo_detector.py      # detect_logo_regions()
│   ├── logo_matcher.py       # compare_images(), clustering
│   ├── logo_replacer.py      # replace_logo()
│   ├── pdf_generator.py      # save_pdf(), preview_pdf()
│   └── job_store.py          # in-memory session/job registry
├── api/
│   ├── routes.py             # REST endpoints
│   └── models.py             # Pydantic schemas
├── uploads/                  # incoming PDFs & logos
├── output/                   # generated PDFs
├── static/
└── templates/
```

## Running

### 1. Install dependencies

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

> EasyOCR downloads model weights on first run and requires internet
> access. If unavailable, set `OCR_ENABLED=false` — detection still
> works fine using the other visual heuristics.

### 2. Start the API

```bash
uvicorn main:app --reload
```

Swagger docs: http://localhost:8000/docs

### 3. (Optional) Start the Streamlit UI

```bash
streamlit run app.py
```

## REST API

| Method | Path | Purpose |
|---|---|---|
| POST | `/upload-pdf` | Upload source PDF, returns `job_id` |
| POST | `/upload-logo` | Upload replacement PNG logo |
| POST | `/detect` | Run smart logo detection |
| GET  | `/preview/{job_id}/{page}` | Rasterized page w/ highlighted detections |
| POST | `/manual-region` | Add a manually-selected logo position |
| DELETE | `/region/{job_id}/{region_id}` | Remove an incorrect detection |
| POST | `/replace` | Replace selected/detected logos |
| GET  | `/download/{job_id}` | Download the finished PDF |
| GET  | `/status/{job_id}` | Job progress |

### Example (cURL)

```bash
JOB=$(curl -s -F file=@proposal.pdf http://localhost:8000/upload-pdf | jq -r .job_id)
curl -s -F job_id=$JOB -F file=@new_logo.png http://localhost:8000/upload-logo
curl -s -F job_id=$JOB http://localhost:8000/detect | jq
curl -s -X POST -H "Content-Type: application/json" \
     -d "{\"job_id\":\"$JOB\"}" http://localhost:8000/replace
curl -s http://localhost:8000/download/$JOB -o rebranded.pdf
```

## Tuning detection

All thresholds live in `config.py` (`Settings` class) — e.g.
`LOGO_SCORE_THRESHOLD`, `MAX_LOGO_AREA_RATIO`, `PHASH_MATCH_THRESHOLD`.
Adjust these if a particular document's logos are unusually large/small
or if false positives/negatives occur.

## Notes & limitations

- Scanned (fully rasterized) pages are supported via OCR-context
  scoring, but very low-resolution scans may reduce match confidence.
- Vector-only logos (drawn with PDF path operators, not an embedded
  raster image) are out of scope for redaction-based replacement in
  this version; the architecture (`ImageCandidate.source`) leaves room
  to add a vector-tracing path later.
- The in-memory `JobStore` is single-process; for multi-worker
  deployments, swap it for Redis/a database.
