"""Tests for report generation (no torch required)."""

import numpy as np
import pytest

from src.report_generator import _severity, compute_confidence, generate_report


def test_confidence_is_mean_of_anomaly_region():
    mask = np.zeros((10, 10), dtype=np.float32)
    mask[:2, :2] = 0.8
    mask[2, 2] = 0.6
    assert compute_confidence(mask, threshold=0.5) == pytest.approx((4 * 0.8 + 0.6) / 5)


def test_confidence_falls_back_to_peak_when_nothing_crosses_threshold():
    mask = np.full((4, 4), 0.1, dtype=np.float32)
    mask[0, 0] = 0.3
    assert compute_confidence(mask) == pytest.approx(0.3)


def test_confidence_is_clipped_to_unit_range():
    mask = np.full((3, 3), 5.0, dtype=np.float32)
    assert compute_confidence(mask) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "score, level",
    [(0.9, "HIGH"), (0.75, "HIGH"), (0.5, "MODERATE"), (0.40, "MODERATE"), (0.1, "LOW")],
)
def test_severity_levels(score, level):
    assert _severity(score) == level


def test_generate_report_returns_pdf_bytes():
    original = (np.random.default_rng(0).random((64, 64)) * 255).astype(np.uint8)
    heatmap = np.zeros((64, 64, 3), dtype=np.uint8)
    pdf = generate_report(original, heatmap, confidence=0.62, notes="Synthetic test slice.")
    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 1000
