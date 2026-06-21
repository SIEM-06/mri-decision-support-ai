"""Image utilities for the Brain MRI Decision Support System.

Handles loading, preprocessing/normalization into model-ready tensors, and
rendering the model's prediction as a colored heatmap overlaid on the source
slice. All processing is local (numpy / OpenCV / torch).
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

# Matches the pre-trained brain-segmentation-pytorch U-Net training size.
DEFAULT_INPUT_SIZE = 256


def load_image(path: str) -> np.ndarray:
    """Load an image from disk as an RGB uint8 array.

    Raises:
        FileNotFoundError: if the image cannot be read.
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_rgb(array: np.ndarray) -> np.ndarray:
    """Coerce a grayscale or RGB array to a 3-channel RGB uint8 image."""
    arr = array
    if arr.dtype != np.uint8:
        a_min, a_max = float(arr.min()), float(arr.max())
        scale = (a_max - a_min) if a_max > a_min else 1.0
        arr = ((arr - a_min) / scale * 255.0).astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
    return arr


def preprocess(
    image: np.ndarray, input_size: int = DEFAULT_INPUT_SIZE
) -> tuple[torch.Tensor, np.ndarray]:
    """Normalize and convert an RGB image into a model-ready tensor.

    Returns:
        (tensor, resized_rgb) where tensor has shape (1, 3, input_size,
        input_size) and resized_rgb is the uint8 image used for overlay.
    """
    rgb = to_rgb(image)
    resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)

    arr = resized.astype(np.float32)
    # Per-channel z-score normalization (mean/std), guarding against zero std.
    mean = arr.reshape(-1, 3).mean(axis=0)
    std = arr.reshape(-1, 3).std(axis=0)
    std[std == 0] = 1.0
    arr = (arr - mean) / std

    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor, resized


def overlay_heatmap(
    base_rgb: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay a probability mask as a colored heatmap on the base image.

    Args:
        base_rgb: RGB uint8 image (H, W, 3).
        mask: float prediction in [0, 1], any 2D size (resized to base).
        alpha: heatmap blending weight.
        colormap: OpenCV colormap constant.

    Returns:
        Blended RGB uint8 image (H, W, 3).
    """
    base = to_rgb(base_rgb)
    h, w = base.shape[:2]

    m = np.asarray(mask, dtype=np.float32)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    m = np.clip(m, 0.0, 1.0)

    heat = (m * 255.0).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, colormap)
    heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(base, 1.0 - alpha, heat_color, alpha, 0.0)
    return blended


def save_image(path: str, rgb: np.ndarray) -> None:
    """Save an RGB uint8 image to disk (converted to BGR for OpenCV)."""
    bgr = cv2.cvtColor(to_rgb(rgb), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(path, bgr):
        raise IOError(f"Failed to write image to: {path}")
    logger.info("Saved image to %s", path)
