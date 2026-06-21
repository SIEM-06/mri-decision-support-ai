"""End-to-end PoC executor for the Brain MRI Decision Support System.

Pipeline: acquire a sample MRI brain slice -> preprocess -> run local U-Net
inference -> overlay prediction as a heatmap -> save data/output_heatmap.png.

100% local, Zero-API: the only network use is the first-time, cached download
of the public pre-trained model and an optional sample image. If the sample
image cannot be fetched, a synthetic MRI-like slice is generated instead.
"""

from __future__ import annotations

import logging
import os
import sys
from urllib.request import urlopen

import numpy as np

# Make the `src` package importable when running from the project root.
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.image_utils import overlay_heatmap, preprocess, save_image, to_rgb  # noqa: E402
from src.inference import BrainSegmenter  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("test_poc")

DATA_DIR = os.path.join(ROOT, "data")
OUTPUT_PATH = os.path.join(DATA_DIR, "output_heatmap.png")

# Public sample brain MRI slice (grayscale). Falls back to synthetic if blocked.
SAMPLE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/2/24/"
    "MRI_brain_sagittal_section.jpg/480px-MRI_brain_sagittal_section.jpg"
)


def generate_synthetic_mri(size: int = 256) -> np.ndarray:
    """Create a deterministic MRI-like grayscale slice as a fallback.

    Produces a soft elliptical 'brain' with a brighter focal region so the
    pipeline has plausible structure to segment.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size / 2.0, size / 2.0

    # Elliptical skull/brain envelope.
    ellipse = ((xx - cx) / (size * 0.40)) ** 2 + ((yy - cy) / (size * 0.46)) ** 2
    brain = np.clip(1.0 - ellipse, 0.0, 1.0)

    # A brighter focal "lesion-like" blob, off-center.
    bx, by = size * 0.62, size * 0.42
    blob = np.exp(-(((xx - bx) ** 2 + (yy - by) ** 2) / (2 * (size * 0.07) ** 2)))

    rng = np.random.default_rng(42)
    texture = rng.normal(0.0, 0.03, size=(size, size)).astype(np.float32)

    img = brain * 0.7 + blob * 0.6 + texture
    img = np.clip(img, 0.0, 1.0)
    return (img * 255.0).astype(np.uint8)


def fetch_sample_image(timeout: float = 10.0) -> np.ndarray:
    """Try to download a public MRI slice; fall back to a synthetic one."""
    try:
        import cv2

        logger.info("Attempting to download sample MRI slice...")
        with urlopen(SAMPLE_URL, timeout=timeout) as resp:
            buf = np.frombuffer(resp.read(), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Decoded image was empty.")
        logger.info("Downloaded sample image with shape %s.", img.shape)
        return img
    except Exception as exc:
        logger.warning("Sample download failed (%s); using synthetic MRI.", exc)
        return generate_synthetic_mri()


def main() -> int:
    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. Acquire a sample slice.
    raw = fetch_sample_image()
    rgb = to_rgb(raw)

    # 2. Preprocess into a model-ready tensor (and matching overlay base).
    tensor, base = preprocess(rgb)

    # 3. Load model + run local inference.
    try:
        segmenter = BrainSegmenter(prefer_gpu=True)
        mask = segmenter.predict(tensor).numpy()
    except Exception as exc:
        logger.error("Inference pipeline failed: %s", exc)
        return 1

    logger.info(
        "Prediction mask: shape=%s, min=%.3f, max=%.3f",
        mask.shape,
        float(mask.min()),
        float(mask.max()),
    )

    # 4. Overlay heatmap and save.
    result = overlay_heatmap(base, mask)
    save_image(OUTPUT_PATH, result)
    logger.info("Done. Output written to %s", OUTPUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
