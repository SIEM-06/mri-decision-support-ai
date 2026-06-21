"""Streamlit UI for the Brain MRI Decision Support System (Phase 2).

A local, Zero-API decision-support front end: upload a brain MRI slice, run the
pre-trained U-Net locally, and view the original alongside a heatmap overlay.

Run from the project root:
    streamlit run ui/app.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import streamlit as st

# Ensure `src` is importable when launched from the project root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)
sys.path.append(".")  # safety net per Phase 2 requirements

try:
    import cv2

    from src.image_utils import overlay_heatmap, preprocess, to_rgb
    from src.inference import BrainSegmenter, select_device
    from src.report_generator import compute_confidence, generate_report
    IMPORT_ERROR: str | None = None
except Exception as exc:  # pragma: no cover - import-time diagnostics
    IMPORT_ERROR = str(exc)


# --------------------------------------------------------------------------- #
# Page configuration & styling
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Brain MRI Decision Support",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main > div { padding-top: 1.5rem; }
        .stApp { background-color: #0e1117; }
        h1, h2, h3 { color: #e8eef5; }
        .ds-caption { color: #8b97a7; font-size: 0.9rem; }
        .ds-badge {
            display: inline-block; padding: 2px 10px; border-radius: 12px;
            background: #16324f; color: #5fb0ff; font-size: 0.8rem;
            margin-bottom: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_segmenter() -> "BrainSegmenter":
    """Load and cache the segmentation model across reruns/sessions."""
    return BrainSegmenter(prefer_gpu=True)


def read_upload(uploaded_file) -> np.ndarray:
    """Decode an uploaded image file into an RGB uint8 array."""
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unsupported or corrupted image file.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- #
# Sidebar — system information / status
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🧠 System Status")
    st.markdown('<span class="ds-badge">Zero-API · 100% Local</span>', unsafe_allow_html=True)

    if IMPORT_ERROR:
        st.error("Backend modules failed to import.")
        st.code(IMPORT_ERROR, language="text")
    else:
        try:
            device = select_device(prefer_gpu=True)
            st.success(f"Compute device: `{device}`")
        except Exception as exc:
            st.warning(f"Device probe issue: {exc}")

        st.markdown("---")
        st.markdown("**Model:** brain-segmentation U-Net")
        st.markdown("**Input:** 3-channel · 256×256")
        st.markdown("**Output:** probability heatmap")

    st.markdown("---")
    st.caption(
        "Research/PoC tool. Not a medical device. Outputs must not be used "
        "for clinical diagnosis."
    )


# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #
st.title("Brain MRI Decision Support System")
st.markdown(
    '<p class="ds-caption">Upload a brain MRI slice to generate a local '
    "segmentation heatmap overlay.</p>",
    unsafe_allow_html=True,
)

if IMPORT_ERROR:
    st.stop()

uploaded = st.file_uploader(
    "Upload an MRI slice",
    type=["png", "jpg", "jpeg"],
    help="Supported formats: PNG, JPG, JPEG.",
)

if uploaded is None:
    st.info("⬆️ Upload a PNG/JPG/JPEG image to begin.")
    st.stop()

# 1. Decode the upload safely.
try:
    rgb = read_upload(uploaded)
except Exception as exc:
    st.error(f"Could not read the uploaded file: {exc}")
    st.stop()

# 2. Run the local inference pipeline.
try:
    with st.spinner("Running local segmentation model..."):
        segmenter = get_segmenter()
        tensor, base = preprocess(rgb)
        mask = segmenter.predict(tensor).numpy()
        result = overlay_heatmap(base, mask)
except Exception as exc:
    st.error("Inference failed while processing the image.")
    st.exception(exc)
    st.stop()

# 3. Display results side-by-side.
st.markdown("### Results")
col_orig, col_heat = st.columns(2, gap="large")

with col_orig:
    st.markdown("#### Original")
    st.image(rgb, use_container_width=True, clamp=True)

with col_heat:
    st.markdown("#### Segmentation Heatmap")
    st.image(result, use_container_width=True, clamp=True)

# 4. Summary metrics (incl. model confidence) + downloads.
confidence = compute_confidence(mask)
activation = float(np.clip(mask, 0.0, 1.0).mean())

st.markdown("### Decision Support Metrics")
m1, m2, m3 = st.columns(3)
m1.metric("Anomaly Confidence", f"{confidence * 100:.1f}%")
m2.metric("Mean activation", f"{activation * 100:.1f}%")
m3.metric("Peak probability", f"{float(mask.max()) * 100:.1f}%")

st.markdown("---")
st.markdown("### Export")

# Optional case metadata for the report.
meta_l, meta_r = st.columns(2)
patient_id = meta_l.text_input("Patient / Case ID", value="ANONYMIZED")
notes = meta_r.text_input("Radiologist notes (optional)", value="")

dl_png, dl_pdf = st.columns(2)

# Heatmap PNG download.
try:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(to_rgb(result), cv2.COLOR_RGB2BGR))
    if ok:
        dl_png.download_button(
            "⬇️ Download heatmap (PNG)",
            data=buf.tobytes(),
            file_name="output_heatmap.png",
            mime="image/png",
            use_container_width=True,
        )
except Exception:
    pass

# Medical PDF report generation.
if dl_pdf.button(
    "📄 Generate & Download Medical Report (PDF)", use_container_width=True
):
    try:
        with st.spinner("Building medical report..."):
            pdf_bytes = generate_report(
                original_image=rgb,
                heatmap_image=result,
                confidence=confidence,
                patient_id=patient_id.strip() or "ANONYMIZED",
                notes=notes.strip() or None,
            )
        st.success("Report generated.")
        st.download_button(
            "⬇️ Download Report (PDF)",
            data=pdf_bytes,
            file_name="mri_decision_support_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    except Exception as exc:
        st.error("Failed to generate the PDF report.")
        st.exception(exc)
