"""
app.py
======
Optional Streamlit frontend for the AI PDF Logo Replacer.

This is a thin client over the FastAPI backend (see main.py) - it does
no PDF/image processing itself, only orchestrates the REST calls and
renders results, previews, and progress.

Run the backend first:
    uvicorn main:app --reload

Then run this app:
    streamlit run app.py
"""

from __future__ import annotations

import os
import time

import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="AI PDF Logo Replacer", page_icon="🖼️", layout="wide")


# ----------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------
def _init_state():
    defaults = {
        "job_id": None,
        "detection_report": None,
        "replace_report": None,
        "pdf_uploaded": False,
        "logo_uploaded": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def api_post(path: str, **kwargs):
    resp = requests.post(f"{API_BASE}{path}", **kwargs)
    if not resp.ok:
        st.error(f"API error ({resp.status_code}): {resp.text}")
        resp.raise_for_status()
    return resp


def api_get(path: str, **kwargs):
    resp = requests.get(f"{API_BASE}{path}", **kwargs)
    if not resp.ok:
        st.error(f"API error ({resp.status_code}): {resp.text}")
        resp.raise_for_status()
    return resp


# ----------------------------------------------------------------------
# Sidebar - step tracker
# ----------------------------------------------------------------------
st.title("🖼️ AI PDF Logo Replacer")
st.caption(
    "Upload a sponsorship PDF and a replacement logo. The AI finds every "
    "sponsor logo placement automatically — no hardcoded brand — and "
    "swaps it in, preserving layout, text, and PDF quality."
)

with st.sidebar:
    st.header("Workflow")
    steps = [
        ("1. Upload PDF", st.session_state.pdf_uploaded),
        ("2. Upload Logo", st.session_state.logo_uploaded),
        ("3. Detect Logos", st.session_state.detection_report is not None),
        ("4. Replace & Download", st.session_state.replace_report is not None),
    ]
    for label, done in steps:
        st.checkbox(label, value=done, disabled=True)
    if st.session_state.job_id:
        st.caption(f"Job ID: `{st.session_state.job_id}`")
    if st.button("🔄 Start over"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ----------------------------------------------------------------------
# Step 1 & 2: Uploads
# ----------------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Step 1 — Upload PDF")
    pdf_file = st.file_uploader("Sponsorship proposal / brochure / pitch deck", type=["pdf"])
    if pdf_file and st.button("Upload PDF", type="primary"):
        with st.spinner("Uploading PDF..."):
            files = {"file": (pdf_file.name, pdf_file.getvalue(), "application/pdf")}
            data = {}
            if st.session_state.job_id:
                data["job_id"] = st.session_state.job_id
            resp = api_post("/upload-pdf", files=files, data=data).json()
            st.session_state.job_id = resp["job_id"]
            st.session_state.pdf_uploaded = True
        st.success("PDF uploaded.")

with col2:
    st.subheader("Step 2 — Upload Replacement Logo")
    logo_file = st.file_uploader("Company logo (PNG, transparent background recommended)",
                                  type=["png"])
    if logo_file and st.button("Upload Logo", type="primary",
                                disabled=not st.session_state.job_id):
        with st.spinner("Uploading logo..."):
            files = {"file": (logo_file.name, logo_file.getvalue(), "image/png")}
            data = {"job_id": st.session_state.job_id}
            api_post("/upload-logo", files=files, data=data)
            st.session_state.logo_uploaded = True
        st.success("Logo uploaded.")
        st.image(logo_file, width=150)

st.divider()

# ----------------------------------------------------------------------
# Step 3: Detect
# ----------------------------------------------------------------------
st.subheader("Step 3 — Detect Sponsor Logos")
can_detect = st.session_state.pdf_uploaded
if st.button("🔍 Run Smart Detection", disabled=not can_detect, type="primary"):
    with st.spinner("Analyzing pages, extracting images, scoring logo candidates..."):
        report = api_post("/detect", data={"job_id": st.session_state.job_id}).json()
        st.session_state.detection_report = report

if st.session_state.detection_report:
    report = st.session_state.detection_report
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pages", report["total_pages"])
    m2.metric("Images scanned", report["total_images_scanned"])
    m3.metric("Logos found", report["total_logos_found"])
    m4.metric("Unique logo designs", report["clusters"])
    st.caption(f"Detection completed in {report['processing_time_seconds']}s")

    st.markdown("#### Page previews with highlighted detections")
    page_tabs = st.tabs([f"Page {i + 1}" for i in range(report["total_pages"])])
    for i, tab in enumerate(page_tabs):
        with tab:
            img_resp = api_get(f"/preview/{st.session_state.job_id}/{i}",
                                params={"highlight": True})
            st.image(img_resp.content, use_container_width=True)

    st.markdown("#### Review detections")
    for region in report["regions"]:
        with st.expander(
            f"Page {region['page_number'] + 1} · logo #{region['cluster_id']} · "
            f"confidence {region['confidence']:.0%}"
        ):
            c1, c2 = st.columns([1, 3])
            with c1:
                if region.get("thumbnail_b64"):
                    import base64
                    st.image(base64.b64decode(region["thumbnail_b64"]), width=100)
            with c2:
                st.write(f"Position: ({region['x']:.0f}, {region['y']:.0f}), "
                         f"size {region['width']:.0f}×{region['height']:.0f}")
                st.write("Why flagged: " + "; ".join(region["reasons"]))
                if st.button("❌ Remove this detection", key=f"del_{region['region_id']}"):
                    requests.delete(
                        f"{API_BASE}/region/{st.session_state.job_id}/{region['region_id']}"
                    )
                    st.rerun()

st.divider()

# ----------------------------------------------------------------------
# Step 4: Replace & Download
# ----------------------------------------------------------------------
st.subheader("Step 4 — Replace Logos & Download")
can_replace = (
    st.session_state.detection_report is not None and st.session_state.logo_uploaded
)
if st.button("♻️ Replace All Detected Logos", disabled=not can_replace, type="primary"):
    progress = st.progress(0, text="Replacing logos...")
    with st.spinner("Redacting originals and inserting your logo..."):
        progress.progress(40, text="Rebuilding PDF...")
        result = api_post("/replace", json={"job_id": st.session_state.job_id}).json()
        progress.progress(100, text="Done!")
    st.session_state.replace_report = result

if st.session_state.replace_report:
    result = st.session_state.replace_report
    m1, m2, m3 = st.columns(3)
    m1.metric("Logos found", result["total_logos_found"])
    m2.metric("Logos replaced", result["total_logos_replaced"])
    m3.metric("Processing time", f"{result['processing_time_seconds']}s")

    download_resp = api_get(f"/download/{st.session_state.job_id}")
    st.download_button(
        "⬇️ Download Rebranded PDF",
        data=download_resp.content,
        file_name=result["output_filename"],
        mime="application/pdf",
        type="primary",
    )
