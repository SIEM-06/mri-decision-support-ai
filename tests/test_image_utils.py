"""Tests for preprocessing and heatmap overlay."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.image_utils import DEFAULT_INPUT_SIZE, overlay_heatmap, preprocess, to_rgb  # noqa: E402


def test_to_rgb_converts_grayscale_to_three_channels():
    gray = np.arange(16, dtype=np.uint8).reshape(4, 4)
    rgb = to_rgb(gray)
    assert rgb.shape == (4, 4, 3)
    assert rgb.dtype == np.uint8


def test_to_rgb_rescales_float_input():
    arr = np.linspace(0.0, 1.0, 16, dtype=np.float32).reshape(4, 4)
    rgb = to_rgb(arr)
    assert rgb.min() == 0
    assert rgb.max() == 255


def test_preprocess_returns_model_ready_tensor():
    img = (np.random.default_rng(1).random((120, 90)) * 255).astype(np.uint8)
    tensor, resized = preprocess(img)
    assert tuple(tensor.shape) == (1, 3, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE)
    assert resized.shape == (DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE, 3)
    # z-score normalisation per channel
    assert abs(float(tensor.mean())) < 1e-3


def test_preprocess_handles_constant_image():
    img = np.full((50, 50), 128, dtype=np.uint8)
    tensor, _ = preprocess(img, input_size=32)
    assert torch.isfinite(tensor).all()


def test_overlay_resizes_mask_to_base_image():
    base = np.zeros((40, 60, 3), dtype=np.uint8)
    mask = np.ones((10, 10), dtype=np.float32)
    out = overlay_heatmap(base, mask, alpha=0.5)
    assert out.shape == (40, 60, 3)
    assert out.dtype == np.uint8
    assert out.max() > 0
