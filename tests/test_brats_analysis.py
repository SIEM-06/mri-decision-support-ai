"""Tests for turning a predicted label map into measurements a radiologist can use."""

import numpy as np
import pytest

from src.brats.analysis import analyze_segmentation, summary_sentence

RAS = np.eye(4)                              # voxel index i grows toward patient Right
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])        # BraTS-like: index i grows toward patient Left


def _volume_with_box(i=(10, 30), j=(20, 30), k=(5, 15), shape=(64, 64, 32)):
    labels = np.zeros(shape, dtype=np.uint8)
    labels[i[0]:i[1], j[0]:j[1], k[0]:k[1]] = 2        # edema
    labels[i[0] + 2:i[1] - 2, j[0] + 2:j[1] - 2, k[0] + 2:k[1] - 2] = 1
    labels[i[0] + 4:i[1] - 4, j[0] + 4:j[1] - 4, k[0] + 4:k[1] - 4] = 4
    return labels


def test_volumes_are_reported_in_cm3_using_voxel_size():
    labels = _volume_with_box()
    one_mm = analyze_segmentation(labels, RAS)
    two_mm = analyze_segmentation(labels, np.diag([2.0, 2.0, 2.0, 1.0]))
    assert one_mm["volumes_cm3"]["WT"] == pytest.approx(20 * 10 * 10 / 1000)
    assert two_mm["volumes_cm3"]["WT"] == pytest.approx(8 * one_mm["volumes_cm3"]["WT"])
    assert one_mm["volumes_cm3"]["ET"] <= one_mm["volumes_cm3"]["TC"] <= one_mm["volumes_cm3"]["WT"]


def test_side_follows_patient_orientation_not_array_order():
    labels = _volume_with_box(i=(10, 30))        # low i half of the array
    assert analyze_segmentation(labels, RAS)["side"] == "left"    # i grows to Right, so low i = Left
    assert analyze_segmentation(labels, LPS)["side"] == "right"   # i grows to Left, so low i = Right


def test_midline_crossing_is_flagged_only_when_both_sides_hold_tumour():
    one_side = analyze_segmentation(_volume_with_box(i=(10, 30)), RAS)
    both_sides = analyze_segmentation(_volume_with_box(i=(22, 42)), RAS)   # midline at i = 31.5
    assert one_side["crosses_midline"] is False
    assert both_sides["crosses_midline"] is True


def test_midline_comes_from_the_brain_mask_when_given():
    labels = _volume_with_box(i=(10, 30))
    brain = np.zeros(labels.shape, dtype=bool)
    brain[0:40] = True                            # brain is off-centre in the array: midline at 19.5
    assert analyze_segmentation(labels, RAS, brain_mask=brain)["crosses_midline"] is True


def test_diameters_measure_the_largest_axial_cross_section():
    labels = np.zeros((64, 64, 32), dtype=np.uint8)
    ii, jj = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    labels[((ii - 32) ** 2 + (jj - 32) ** 2) <= 5 ** 2, 8] = 2      # small disc on slice 8
    labels[((ii - 32) / 15.0) ** 2 + ((jj - 32) / 8.0) ** 2 <= 1, 20] = 2   # 30 x 16 ellipse on slice 20
    result = analyze_segmentation(labels, RAS)
    assert result["diameters_mm"]["slice_index"] == 20
    assert result["diameters_mm"]["num_slices"] == 32
    assert result["diameters_mm"]["long"] == pytest.approx(30, abs=1.5)
    assert result["diameters_mm"]["short"] == pytest.approx(16, abs=1.5)
    assert result["key_voxel"][2] == 20


def test_diameters_scale_with_in_plane_voxel_size():
    labels = np.zeros((64, 64, 8), dtype=np.uint8)
    labels[20:40, 30:40, 4] = 2
    a = analyze_segmentation(labels, RAS)["diameters_mm"]
    b = analyze_segmentation(labels, np.diag([2.0, 2.0, 5.0, 1.0]))["diameters_mm"]
    assert b["long"] == pytest.approx(2 * a["long"])


def test_key_point_is_given_in_scanner_millimetres():
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine[:3, 3] = [0.0, 239.0, 0.0]
    result = analyze_segmentation(_volume_with_box(), affine)
    i, j, k = result["key_voxel"]
    assert result["key_mm"] == pytest.approx([-i, 239 - j, k])
    assert _volume_with_box()[i, j, k] > 0        # the point we jump to is inside the tumour


def test_empty_prediction_reports_no_tumour_without_crashing():
    result = analyze_segmentation(np.zeros((16, 16, 16), dtype=np.uint8), RAS)
    assert result["has_tumor"] is False
    assert result["volumes_cm3"] == {"TC": 0.0, "WT": 0.0, "ET": 0.0}
    assert result["diameters_mm"] is None and result["side"] is None
    assert "işaretlemedi" in summary_sentence(result)


def test_summary_sentence_states_the_measurements_in_turkish():
    result = analyze_segmentation(_volume_with_box(), LPS)
    text = summary_sentence(result)
    assert "Sağ hemisferde" in text
    assert "2,0 cm³" in text                       # whole tumour, decimal comma
    assert "Orta hattı geçmiyor" in text
    assert f"kesit {result['diameters_mm']['slice_index'] + 1}/32" in text


def test_summary_sentence_says_when_nothing_enhances():
    labels = np.zeros((32, 32, 16), dtype=np.uint8)
    labels[4:12, 4:12, 4:10] = 2
    assert "Kontrast tutan bölge işaretlenmedi" in summary_sentence(analyze_segmentation(labels, RAS))
